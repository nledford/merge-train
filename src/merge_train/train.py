"""Land a repository's PRs one at a time (memories 276, 320, 327).

usage: train.py [--coderabbit] [--fixes-main] WORKTREE [WORKTREE ...]      e.g. train.py q-2063t q-2052
       train.py --batch [--dry-run] PR [PR [PR]]                           e.g. train.py --batch 2401 2402
       train.py --test                                                     the shipped test suite

The repository, its checkout, its required checks and its local gate come
from merge-train.toml (merge_train/config.py; examples/merge-train.toml).
For each worktree: find its open PR from the branch, rebase onto the base
branch, run the local gate (`[gates] quick`, e.g. `just quick-ci`)
under the heavy-check lock, push with a lease on GitHub's
head, mark ready, turn on auto-merge, wait for the merge, then check main
holds the tested tree. With `--coderabbit` it first asks CodeRabbit to review
the tested head and waits for its verdict (one free PR review an hour, so
asked only when wanted; decision 190's local review comes before the PR).
With `--fixes-main` the first PR skips the wait for green CI on main, since
it is the fix for main's red; the PRs after it wait on main as usual. That
wait ends when main's CI passes, or when the PR that merged as main's tip
passed each check main hasn't finished, on the same files (`proven_past`).

Every progress line starts "train: " (the agent's notify filter); a line
starting "train: STOP" means it stopped and the rest of the list didn't run.
Exit 0 when every PR merged, 1 on a stop, 2 on bad arguments, 3 when another
train holds the train lock or an open PR has auto-merge on.

One train at a time (2026-12-18: a second train rebased and merged #2454
while the first had #2449's merge armed): every train, a batch and a dry run
too, holds state/train.lock from its start to its end, CI waits included. A
second train refuses before it touches any PR, branch or checkout, naming
the holder's command, pid and start time on stderr (not in the train log,
which is the running train's). The lock is an flock, so a train killed
without cleanup leaves it free.

A merge a train armed outlives the train, so a train that leaves its wait
without a merge (a stop, an error, Ctrl-C, SIGTERM) turns off the auto-merge
it armed, and says so loudly if GitHub refuses; and a train, once it holds
the lock, refuses with exit 3 while any open PR into the base branch has
auto-merge on (a train killed with SIGKILL, or a person, armed it), naming
each one. A PR armed into another base (a release branch) merges there by
design and doesn't count.

Guards, each from an incident on 2026-12-06:
- The PR number comes from the branch, never typed (#2073 passed as 2070).
- Ready only once GitHub's head is the tested head (#2058 stalled on a
  pre-rebase head; #2066 merged unrebased after a refused push).
- Each wait has a deadline; a closed PR or a moved head stops it, and a gh
  network error is retried rather than read as "not merged".
- quick-ci failing to compile an item is first treated as mbx's stale
  artifact: one clean rebuild, said aloud (2x on #2066).
- After the merge, main's tree must equal the tested tree.
- A CodeRabbit review with findings on the tested head stops the train, asked
  or not; with `--coderabbit`, auto-merge goes on only after its clean verdict
  (#2077's four findings came after auto-merge was already on).
- Heavy checks take `heavy.lock` (shared with verify.py), so two never run at
  once and slow each other into timeouts.

Required checks only (CI audit option A, 2026-12-16): main's CI and the PR's
checks gate on the ruleset's required checks (read once per run from the
rules API, §13.8's list as fallback) and the jobs they need. A required job
GitHub never started is rerun once; an optional one is ignored. One GitHub
canceled for want of a runner (its not-acquired annotation; macOS arm64
capacity ran out on 2026-12-16) is rerun up to `CAPACITY_RERUNS` times,
after `CAPACITY_BACKOFF_MIN`'s waits, before the train stops. A failed
optional job on main is said and appended to
state/main-optional-failures.log, once per job name per day, to be filed.

Proven checks (#93): main's CI runs again what the merged PR's own CI ran, so
a required check main hasn't finished isn't waited for when that run passed
it, with each step `[ci.proof_steps]` names, on exactly main's files. Rule 276
(a red main stops the train before another PR builds on it) then holds for
the failures main has shown. One more PR may land before a failure shows, no
second one: only the base is gone past, and main's own CI must have passed
the commit before it. The train reads main's CI on a commit it went past
until it passes, before it arms or makes a merge and while one is armed, and
stops when it ends any other way. Unproven is the default, and a batch's
combined tree always waits.

Batches (`--batch`, 2026-12-16; GitHub's merge-queue idea, which needs an
organization's repository): up to three PRs, each green on its own head,
not a draft, not parked, not stacked, with no unread review (and red-first
passed when labeled behaviour), are squashed onto main's tip in the given
order in the train's worktree (.worktrees/train-batch), pairs that conflict
(`git merge-tree`) leaving the batch to land singly. The combined tree runs
quick-ci, is pushed to train/<yyyymmdd-hhmm>, and CI is dispatched on it,
gated on the required checks a dispatch run reports. Green, with every head
and main unchanged, each PR merges through the REST merge pinned to its
tested head, re-read just before, and main's tree is checked after every
merge; a moved main rebuilds and retests (never merges an untested tree), a
run with no verdict in 3 h or a required job GitHub never started is
abandoned and rebuilt. Red: one member is retested alone, and lands if it
passes. Preflight refuses batching if the ruleset turns strict, allows a
method beside squash, or changes the required checks. A PR left out whose
head already contains main's tip and passed merges directly. One JSON
receipt per batch in state/receipts/ (see `Receipt`). `--dry-run` builds and
runs the local gate, prints each decision, and pushes, dispatches and merges
nothing.

The admitted status (#14, shadow mode): the train posts the commit status
`merge-train/admitted` on each PR's exact head: pending while queued or in a
batch, success just before it arms or makes the merge, failure with the
reason when it holds the PR. A push after admission leaves the new head
without it. No ruleset requires it yet, so a post GitHub refuses twice is
said and the train goes on; a dry run posts nothing. `merge-train admit PR`
admits one PR for a hand merge after a batch's checks (a stack aside), with
a receipt.

Open-PR slots (option C, 2026-12-10): at most four open PRs count, every one
but those labeled `parked`, and at most one parked group (one PR or one
stack) is open. A parked PR the train takes must fit a free slot; it then
loses its label before anything rebases or pushes it. On each poll the train
also says every review and failed required check on any open PR, parked ones
too, that it hasn't said before (state/seen-reviews.json).
"""

from __future__ import annotations

import contextlib
import enum
import fcntl
import json
import os
import re
import selectors
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Any, Protocol, Self, cast

from merge_train import config

CONFIG = config.load()
ROOT = CONFIG.root
WORKTREES = CONFIG.worktrees
SCRATCH = CONFIG.state_dir
REPO = (CONFIG.owner, CONFIG.name)
MAIN = CONFIG.base_branch
ORIGIN_MAIN = f"origin/{MAIN}"
MERGE_DEADLINE_S = 2 * 3600
# A merge that gave no answer is unknown: GitHub usually settles a squash
# merge within seconds, so reading the PR every 15 s for 5 min outlasts a
# slow merge and a GitHub hiccup, while a longer silence is an incident a
# person should look at before the train starts anything else.
MERGE_ANSWER_S = 300
MERGE_ANSWER_POLL_S = 15
# A failed read of GitHub is read again every READ_RETRY_S for READ_DEADLINE_S
# (`read_retrying`); a batch's stop then says what it leaves true, NOTHING_RED.
READ_DEADLINE_S = 15 * 60
READ_RETRY_S = 30
# A read's deadline already past: it is tried once.
ONCE = -1.0
NOTHING_RED = "; nothing was counted as red"
REVIEW_DEADLINE_S = 45 * 60
REVIEW_POLL_S = 90
# A rate-limited ask is repeated after the wait CodeRabbit names, this many times.
RATE_LIMIT_RETRIES = 2
HEAVY_LOCK = SCRATCH / "heavy.lock"
GH_TIMEOUT_S: float = 120
# A git call to GitHub (a fetch, a read of a branch's head, a push) can hang
# on the network: past GIT_TIMEOUT_S it is stopped, its outcome unknown (#72).
GIT_TIMEOUT_S: float = 5 * 60
# The most a git call may write on stdout, and on stderr: past it the call is
# stopped and the train with it, so a runaway output can't fill memory.
OUTPUT_CAP = 16 * 2**20
# Once a git call ends, or is stopped, its output is read to its end within
# DRAIN_S: a helper that outlives it (in a session of its own) can't hold
# the train by keeping the output open.
DRAIN_S: float = 5
TRAIN_LOG = SCRATCH / "state" / "train.log"
TRAIN_LOCK = SCRATCH / "state" / "train.lock"
CODERABBIT = CONFIG.coderabbit
# CodeRabbit's summary comment names the commit it last assessed, and says when
# that review left nothing actionable (#2072's summary, 2026-12-06).
ASSESSED = re.compile(r'<!-- change_assessment_commit:"([0-9a-f]{40})" -->')
NO_FINDINGS = "No actionable comments were generated in the recent review."
RATE_LIMITED = "Review rate limited"
RATE_WAIT = re.compile(r"available in (\d+) minutes?")
POLL_S = 90  # when the event listener isn't running
FALLBACK_POLL_S = 600  # with it: a safety net for events missed while it reconnects
# How often main's tip is read while a PR is armed (#63): a git read, no API call.
MAIN_WATCH_S = 60
# CodeRabbit's review body on a PR with findings; a clean review has no such heading.
ACTIONABLE = "## Actionable comments"
EVENTS = ",".join(
    f"com.github.pull_request.{e}.v1"
    for e in ("state.changed", "head.changed", "check_suite.status.changed", "review.submitted")
)
# Another heavy check running in this repository, which the local gate waits
# out (`wait_idle`); none when empty. It looks every BUSY_POLL_S, says so
# again every BUSY_SAY_S, and past BUSY_CAP_S (longer than Ladderback's
# slowest check, mutants) says the check may have hung, still waiting.
BUSY = CONFIG.busy
BUSY_POLL_S = 30
BUSY_SAY_S = 10 * 60
BUSY_CAP_S = 2 * 3600
BUSY_COMMAND_CHARS = 200
# lsof's read of a process's folder; one that doesn't answer in time is unknown.
BUSY_READ_S = 10


class Stop(Exception):
    """The train stops here; the message says why."""


class MergeUnknown(Stop):
    """A merge whose outcome stayed unknown: neither merged nor refused."""


class NoAnswer(Stop):
    """A gh call gave no answer within `GH_TIMEOUT_S`, or a git call to
    GitHub within `GIT_TIMEOUT_S`; GitHub may still have acted on it."""


class GitNoAnswer(NoAnswer):
    """A git call to GitHub gave no answer within `GIT_TIMEOUT_S`; `stderr`
    is what it wrote before it was stopped."""

    def __init__(self, message: str, stderr: str) -> None:
        super().__init__(message)
        self.stderr = stderr


class Busy(Exception):
    """This train may not start: another holds `TRAIN_LOCK`, or an open PR's
    merge is armed (`armed_refusal`). Not a `Stop`: it touched no PR, branch
    or checkout, it exits with its own code, and it says so on stderr alone
    (`refuse`), since the train log is the running train's."""


def say(text: str) -> None:
    """Progress, to stdout and to `TRAIN_LOG`: on 2026-12-10 a train printed
    nothing for 40 min after #2124 merged, and stdout alone couldn't show where
    it stood."""
    line = f"train: {text} ({datetime.now():%H:%M})"
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TRAIN_LOG.open("a") as log:
        log.write(f"{datetime.now():%Y-%m-%d} {line}\n")
    print(line, flush=True)


def gh_limit(args: tuple[str, ...]) -> float | None:
    """`GH_TIMEOUT_S` for a gh call, no limit for anything else `run` runs
    but git, which `git_call` limits."""
    return GH_TIMEOUT_S if args and args[0] == "gh" else None


# A push that gave no answer and printed no bypass, read as neither failed
# nor bypassing a rule: GitHub's head, read next, decides whether it landed.
UNANSWERED_PUSH = subprocess.CompletedProcess(("git", "push"), 0, "", "")
# GitHub's word, on a push's stderr, for a push that bypassed a rule.
BYPASS = re.compile(r"bypass", re.IGNORECASE)
# git's commands that reach GitHub, which `git_call` gives `GIT_TIMEOUT_S`.
NETWORK = frozenset({"fetch", "ls-remote", "push"})
READ_CHUNK = 64 * 1024


def git_call(args: tuple[str, ...], cwd: Path | None) -> subprocess.CompletedProcess:
    """`args`, a git command line, run unattended in `cwd`, with its stdout
    and stderr as text. A call to GitHub (`NETWORK`) that gives no answer
    within `GIT_TIMEOUT_S` is stopped: NoAnswer, since what it did on GitHub
    is unknown. A call that writes more than `OUTPUT_CAP` bytes on either
    stream is stopped there: Stop. A stop kills the call's whole process
    group, so a helper it started (git-remote-https, ssh) can't keep its
    output open. Once the call ends its output is read within `DRAIN_S`;
    a helper that escaped the group and holds it open past that is a Stop."""
    named = " ".join(args[:3])
    with subprocess.Popen(
        args,
        cwd=cwd,
        # git reads nothing on stdin here, and a credential prompt reads the terminal, not stdin.
        stdin=subprocess.DEVNULL,  # pragma: no mutate
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as proc:
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            kill_group(proc)

        timer = None
        if args[1] in NETWORK:
            timer = threading.Timer(GIT_TIMEOUT_S, expire)
            timer.start()
        output = Output(proc)
        try:
            code = proc.wait()
        except BaseException:
            kill_group(proc)
            raise
        finally:
            if timer is not None:
                timer.cancel()
    drained = output.drained(DRAIN_S)
    if output.over.is_set():
        raise Stop(f"`{named}` wrote more than {OUTPUT_CAP} bytes; stopped it")
    err = output.text(1)
    if expired.is_set():
        raise GitNoAnswer(f"`{named}` gave no answer in {GIT_TIMEOUT_S:g} s", err)
    if not drained:
        raise Stop(f"`{named}` ended, but its output stayed open past {DRAIN_S:g} s")
    return subprocess.CompletedProcess(
        args,  # pragma: no mutate (no caller reads it)
        code,
        output.text(0),
        err,
    )


def kill_group(proc: subprocess.Popen) -> None:
    """Kill `proc`'s process group (`git_call` starts each in its own),
    unless `proc` has already been waited for."""
    if proc.returncode is None:
        # A group already gone: none left (ProcessLookupError), or, on
        # macOS, only processes that ended and weren't waited for (EPERM).
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)


class Output:
    """A git call's stdout and stderr, each read by a daemon thread of its
    own from a copy of its pipe that the thread closes: the call's own
    pipes can close under it, and a helper that keeps one open past the
    call holds only the thread, never the train. Past `OUTPUT_CAP` bytes on
    either, `over` is set and the call's process group killed, so the other
    ends too."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.over = threading.Event()
        self.taken = (bytearray(), bytearray())
        # git_call pipes both, so neither is None.
        out, err = cast(IO[bytes], proc.stdout), cast(IO[bytes], proc.stderr)  # pragma: no mutate (cast does nothing)
        self.readers = [
            threading.Thread(
                target=self.drain, args=(proc, os.dup(pipe.fileno()), read), name="git output", daemon=True
            )
            for pipe, read in zip((out, err), self.taken)
        ]
        for reader in self.readers:
            reader.start()

    def drain(self, proc: subprocess.Popen, fd: int, read: bytearray) -> None:
        try:
            while chunk := os.read(fd, READ_CHUNK):
                read += chunk
                if len(read) > OUTPUT_CAP:
                    self.over.set()
                    kill_group(proc)
                    return
        finally:
            os.close(fd)

    def drained(self, within: float) -> bool:
        """Whether both streams were read to their ends, each given `within` seconds."""
        for reader in self.readers:
            reader.join(within)
        return not any(reader.is_alive() for reader in self.readers)

    def text(self, stream: int) -> str:
        """Stdout (0) or stderr (1) as read so far, as text."""
        return bytes(self.taken[stream]).decode(errors="replace")


def gh_env() -> dict[str, str]:
    """The environment for a gh call: no pager, and GH_REPO naming the
    configured repository, since gh otherwise takes the repository from the
    working directory's remote, which may be another project's."""
    return {**os.environ, "GH_PAGER": "cat", "GH_REPO": CONFIG.repo}


def run(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    """A command's stdout; Stop when it fails, unless `check` is False. git
    runs through `git_call`, with its limits."""
    if args[0] == "git":
        done = git_call(args, cwd)
    else:
        try:
            done = subprocess.run(
                args,
                cwd=cwd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                env=gh_env(),  # harmless to anything but gh, which needs it
                check=False,  # pragma: no mutate (subprocess.run's default: dropping it changes nothing)
                timeout=gh_limit(args),
            )
        except subprocess.TimeoutExpired:
            raise NoAnswer(f"`{' '.join(args[:3])}` gave no answer in {GH_TIMEOUT_S:g} s") from None
    if check and done.returncode != 0:
        raise Stop(f"`{' '.join(args[:3])}` failed: {(done.stderr or done.stdout).strip()[-300:]}")
    return done.stdout.strip()


def gh_json(*args: str) -> dict | list | None:
    """A gh JSON answer, or None on a network or API error or no answer in
    time (retried by the caller)."""
    try:
        done = subprocess.run(
            ("gh", *args),
            capture_output=True,
            text=True,  # pragma: no mutate (json.loads reads bytes as well as text)
            stdin=subprocess.DEVNULL,
            env=gh_env(),
            check=False,  # pragma: no mutate (subprocess.run's default: dropping it changes nothing)
            timeout=GH_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return None
    if done.returncode != 0:
        return None
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        return None


# The commit status that says the train admitted a PR's head for merge (#14).
# Shadow mode: posted beside what merges, for comparison; no ruleset requires
# it yet, so a post that fails is said and the train goes on.
ADMITTED = "merge-train/admitted"
# GitHub refuses a status description longer than this.
STATUS_DESCRIPTION_MAX = 140
# A failed post is tried again once, then said and left.
STATUS_TRIES = 2
# A post waits at most this long: advisory, it mustn't hold a merge back.
STATUS_TIMEOUT_S: float = 15


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, 4th, … 11th, 12th, 13th, … 21st."""
    suffix = "th" if n % 100 in {11, 12, 13} else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def status_description(text: str) -> str:
    """`text` on one line, cut to GitHub's limit with an ellipsis."""
    line = " ".join(text.split())
    return line if len(line) <= STATUS_DESCRIPTION_MAX else line[: STATUS_DESCRIPTION_MAX - 1] + "…"


def post_admitted(sha: str | None, state: str, description: str) -> bool:
    """Post `ADMITTED` on `sha`, GitHub's exact head of a PR: a status is
    pinned to its commit, so a push leaves the new head without one. Advisory
    in shadow mode: a failed post is tried once more, then said, and the train
    goes on; it never raises. Whether GitHub took it. No head, no post."""
    if not sha:
        return False
    args = (
        "gh", "api", "-X", "POST", f"repos/{CONFIG.repo}/statuses/{sha}",
        "-f", f"state={state}", "-f", f"context={ADMITTED}", "-f", f"description={status_description(description)}",
    )  # fmt: skip
    for attempt in range(1, STATUS_TRIES + 1):
        try:
            done = subprocess.run(
                args,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                env=gh_env(),
                check=False,  # pragma: no mutate (subprocess.run's default: dropping it changes nothing)
                timeout=STATUS_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            failure = f"no answer in {STATUS_TIMEOUT_S:g} s"
        else:
            if done.returncode == 0:
                return True
            failure = (done.stderr or done.stdout).strip()[-300:]
        if attempt == STATUS_TRIES:
            say(f"couldn't post {ADMITTED} {state} on {sha[:9]} ({failure}); going on: the status is advisory")
    return False


# What a hold says when the train was interrupted (Ctrl-C, SIGTERM, an error).
INTERRUPTED = "held: the train was interrupted"


def held_why(error: BaseException) -> str:
    """The `ADMITTED` failure's description for what ended a landing."""
    return f"held: {error}" if isinstance(error, Stop) else INTERRUPTED


def queued_head(name: str) -> str | None:
    """GitHub's head of the PR worktree `name` lands, read once; None when
    it can't be told (no worktree, no branch, a failed read, no one open PR)."""
    wt = WORKTREES / name
    if not wt.is_dir():
        return None
    try:
        branch = run("git", "branch", "--show-current", cwd=wt)
    except Stop:
        return None
    if not branch:
        return None
    match branch_prs(branch):
        case [pr]:
            return pr.get("headRefOid")
    return None


PR_STATE = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      state headRefOid mergeCommit { oid }
      reviews(last: 20) { nodes { author { login } state body commit { oid } } }
      comments(last: 30) { nodes { author { login } body createdAt } }
      commits(last: 1) { nodes { commit { oid statusCheckRollup { contexts(first: 100) {
        pageInfo { hasNextPage }
        nodes {
          ... on CheckRun { name conclusion databaseId isRequired(pullRequestNumber: $number) }
          ... on StatusContext { context state createdAt isRequired(pullRequestNumber: $number) }
        }
      } } } } }
    }
  }
}"""


def pr_state(pr: int) -> dict | None:
    """State, head, merge commit and every check of the PR, in one GraphQL call."""
    answer = gh_json(
        "api",
        "graphql",
        "-f",
        f"query={PR_STATE}",
        "-F",
        f"owner={REPO[0]}",
        "-F",
        f"name={REPO[1]}",
        "-F",
        f"number={pr}",
    )
    root = answer if isinstance(answer, dict) else {}
    view = ((root.get("data") or {}).get("repository") or {}).get("pullRequest")
    return view if isinstance(view, dict) and whole(view) else None


def whole(view: dict) -> bool:
    """Whether PR_STATE's answer holds every check of the PR's head: its
    rollup is of the head commit and fits one page. Anything else is a failed
    read, never an answer."""
    commits = (view.get("commits") or {}).get("nodes") or []
    commit = (commits[0] if commits else {}).get("commit") or {}
    contexts = (commit.get("statusCheckRollup") or {}).get("contexts") or {}
    return commit.get("oid") == view.get("headRefOid") and not (contexts.get("pageInfo") or {}).get("hasNextPage")


def merge_async(pr: int, head: str, title: str) -> None:
    """Merge a PR GitHub counts in a stack (no auto-merge, no plain merge; memory
    441), pinned to the tested head; the wait loop then sees it merged."""
    if not title:
        title = run("gh", "pr", "view", str(pr), "--json", "title", "--jq", ".title")
    run(
        "gh",
        "api",
        "-X",
        "PUT",
        f"repos/{REPO[0]}/{REPO[1]}/pulls/{pr}/merge-async",
        "-f",
        f"sha={head}",
        "-f",
        "merge_method=squash",
        "-f",
        "merge_action=direct_merge",
        "-F",
        "bypass_rules=false",
        "-f",
        f"commit_title={title} (#{pr})",
    )
    say(f"#{pr} checks passed; merge asked at {head[:9]}")


class Listener:
    """`gh event listen --follow` on one PR: `wait` returns early when the PR's state,
    head or a check suite changes, and on the stream's attach message (the moment to
    re-read, since earlier events aren't replayed). If gh can't listen, `alive` is
    False and the caller polls."""

    def __init__(self, pr: int) -> None:
        self.url = f"https://github.com/{REPO[0]}/{REPO[1]}/pull/{pr}"
        self.proc: subprocess.Popen | None = None
        self.sel = selectors.DefaultSelector()

    def __enter__(self) -> Self:
        try:
            self.proc = subprocess.Popen(
                ("gh", "event", "listen", "--resource", self.url, "--event", EVENTS, "--follow"),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=gh_env(),
            )
        except OSError:
            return self
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream is not None:
                os.set_blocking(stream.fileno(), False)
                self.sel.register(stream, selectors.EVENT_READ)
        return self

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def wait(self, timeout: float) -> bool:
        """Wait up to `timeout`; whether an event (or the stream's end) woke it."""
        if not self.alive:
            time.sleep(timeout)
            return False
        ready = self.sel.select(timeout)
        for key, _ in ready:
            try:
                data = os.read(key.fd, 65536)  # drain; b"" means the stream closed
            except BlockingIOError:
                continue
            if data == b"":
                self.sel.unregister(key.fileobj)
        return bool(ready)

    def __exit__(self, *_: object) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.sel.close()


class ArmedListener(Listener):
    """The Listener of an armed PR, which also watches main (#63): GitHub
    merges an armed PR onto whatever main is, untested. Each `wait_watching`
    reads main's tip at once, then every MAIN_WATCH_S, and ends early, with
    `moved` set, once main's tip first isn't `base`, the main the PR was
    tested on, or on an event."""

    def __init__(self, pr: int, wt: Path, base: str) -> None:
        super().__init__(pr)
        self.pr, self.wt, self.base = pr, wt, base
        self.moved: str | None = None
        self.unread_said = False  # pragma: no mutate (None reads as not said, as False does)

    def look(self) -> bool:
        """Read main's tip; whether it moved off `base` (then `moved`). A
        failed read is unknown, said once while the PR is armed."""
        tip = main_tip(self.wt)
        if tip is None:
            if not self.unread_said:
                say(f"#{self.pr}: can't read main's tip while it is armed; the train goes on reading it")
                self.unread_said = True
            return False
        if tip != self.base:
            self.moved = tip
        return self.moved is not None

    def wait_watching(self, timeout: float) -> None:
        end = time.monotonic() + timeout
        while True:
            # Only a new move ends the wait early: once main moved, a wait still takes its time.
            if self.moved is None and self.look():
                return
            left = end - time.monotonic()
            if left <= 0:
                return
            if super().wait(min(left, MAIN_WATCH_S)):
                self.look()  # an event: main may have moved with it
                return


@contextlib.contextmanager
def heavy_lock(who: str, tell=None):
    """Hold `heavy.lock` while a heavy check runs. A second holder waits,
    saying who holds it; the lock goes with the process, so a killed run
    never leaves it held."""
    tell = tell or say
    HEAVY_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with HEAVY_LOCK.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            tell(f"waiting for the heavy-check lock: {f.read().strip() or 'held'}")
            fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        f.truncate()
        f.write(f"{who} (pid {os.getpid()}, since {datetime.now():%H:%M})")
        f.flush()
        try:
            yield
        finally:
            f.seek(0)
            f.truncate()
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)


def armed_refusal(prs: list[dict]) -> str | None:
    """Why no train may start beside these open PRs: one into the base branch
    has auto-merge on. A merge a train armed outlives it (a train killed with
    SIGKILL can't turn it off), and GitHub would make it beside this train's
    merges, on a base neither tested. A PR into another base (a release
    branch) merges there by arming, by design, and never lands beside the
    train's merges. None when no such PR is armed."""
    armed = [
        f"#{pr.get('number')} ({pr.get('title')})"
        for pr in prs
        if pr.get("autoMergeRequest") and pr.get("baseRefName") == MAIN
    ]
    if not armed:
        return None
    return (
        f"auto-merge is on for {', '.join(armed)}: GitHub would merge it beside this train's merges, "
        "on a base neither tested; let it merge or turn it off (`gh pr merge <number> --disable-auto`), "
        f"then start the train; {UNTOUCHED}"
    )


# What a refused train did: it may have made the state dir and the lock file.
UNTOUCHED = "this one touched no PR, branch or checkout"


def refuse(busy: Busy) -> None:
    """A refused train's one line, on stderr alone: `say` would append it to
    the train log, where a watcher of the running train would read "train:
    STOP" while that train runs on. stderr is line-buffered, so the line
    needs no flush."""
    print(f"train: STOP: {busy}", file=sys.stderr)


@contextlib.contextmanager
def train_lock(argv: list[str]):
    """One train at a time, single or batch, a dry run too: held from before
    the first read to the train's end, through every wait for CI. A second
    train raises `Busy` at once, naming the holder from the line the holder
    wrote. The lock is an flock, which goes with the process that holds it:
    a train killed without cleanup (SIGKILL, a crash) never leaves it held,
    and the next holder overwrites the dead one's line. The child processes
    a train starts don't inherit it (Python opens files non-inheritable).

    Holding it, the train raises `Busy` too while an open PR has auto-merge
    on (`armed_refusal`). While it is held, SIGTERM raises SystemExit, so a
    train stopped that way still turns off the auto-merge it armed."""
    before = signal.signal(signal.SIGTERM, terminated)
    try:
        with locked(argv):
            # Read first: until it answers, the train has touched nothing.
            refusal = armed_refusal(
                read_retrying("the open PRs", open_prs, then="; the train touched no PR, branch or checkout")
            )
            if refusal:
                raise Busy(refusal)
            try:
                yield
            finally:
                disarm_left()
                say_unfinished()
    finally:
        signal.signal(signal.SIGTERM, before)


def terminated(signum: int, frame: object) -> None:
    """SIGTERM as an exception, as SIGINT's KeyboardInterrupt is, so the
    train's cleanup runs on the way out."""
    raise SystemExit(128 + signum)


@contextlib.contextmanager
def locked(argv: list[str]):
    """`TRAIN_LOCK`, taken with the holder's line written, or `Busy`."""
    TRAIN_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with TRAIN_LOCK.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            holder = f.read().strip()
            if not holder:
                # Taken, its line not yet written: a holder's first moment.
                raise Busy(
                    "another train holds state/train.lock (it hasn't said who it is yet); " + UNTOUCHED
                ) from None
            raise Busy(f"another train holds state/train.lock: {holder}; {UNTOUCHED}") from None
        f.seek(0)
        f.truncate()
        started = datetime.now().astimezone().isoformat(timespec="seconds")
        f.write(f"merge-train run {shlex.join(argv)} (pid {os.getpid()}, since {started})")
        f.flush()
        yield


# What CI runs on a docs-only change, step for step.
DOCS_CHECKS = CONFIG.docs_gates
MAIN_DEADLINE_S = 90 * 60
BUNDLES = SCRATCH / "bundles"
SLOT_LIMIT = CONFIG.slot_limit
PARKED = CONFIG.parked_label
STACKED_ON = re.compile(r"stacked on #(\d+)", re.IGNORECASE)
WATCH_STATE = SCRATCH / "state" / "seen-reviews.json"
WATCH_EVERY_S = 60


# --- decisions, kept pure so tests/ covers them -------------------------------


class Wait(enum.Enum):
    MERGED = "merged"
    KEEP_WAITING = "keep waiting"
    CLOSED = "closed without merging"
    HEAD_MOVED = "head moved on GitHub"
    CHECK_FAILED = "a check failed"
    REVIEW_FINDINGS = "a review on the tested head has findings"


# The ruleset's required checks as the configuration lists them: the
# fallback when GitHub's rules API gives no answer.
REQUIRED_FALLBACK = CONFIG.required_checks
# Conclusions that fail a PR. CANCELLED is left out: a rerun cancels the attempt it replaces.
FAILED_RUN = {"FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ACTION_REQUIRED"}
FAILED_STATUS = {"FAILURE", "ERROR"}
# A required check's buckets (`bucket`) that let a PR merge.
READY = {"pass", "skipping"}


def failed_contexts(pr: dict) -> list[dict]:
    """The failed check runs and commit statuses on the PR's head commit, each
    check judged by its newest run, from the GraphQL answer."""
    return [node for node in newest_contexts(pr) if failed(node)]


def failed(node: dict) -> bool:
    return node.get("conclusion") in FAILED_RUN or node.get("state") in FAILED_STATUS


def newest_contexts(pr: dict) -> list[dict]:
    """The newest entry of each check on the PR's head commit, in the rollup's
    order of first appearance: GitHub judges a check by its newest run, and a
    rerun (a title edit's `edited` run) leaves the older run in the rollup.
    A check run's databaseId orders it (higher is newer), as GitHub created
    them: a run's start doesn't, since a later run can start first or in the
    same second. A commit status is ordered by its creation. A check run and a
    commit status of one name are judged apart. An entry with no order (no
    numeric id, no creation time; GitHub always gives them) counts as the
    newest, a cautious default: a pass that is ordered can't hide it. A tie
    counts a failure, since which came last is unknown."""
    commits = (pr.get("commits") or {}).get("nodes") or []
    rollup = ((commits[0] if commits else {}).get("commit") or {}).get("statusCheckRollup") or {}
    newest: dict[tuple[bool, str], dict] = {}
    for node in (rollup.get("contexts") or {}).get("nodes") or []:
        status = node.get("context") is not None
        key = (status, check_name(node))
        held = newest.get(key)
        if held is None or (
            later(created(node), created(held), failed(node))
            if status
            else later(run_id(node), run_id(held), failed(node))
        ):
            newest[key] = node
    return list(newest.values())


def run_id(node: dict) -> int | None:
    value = node.get("databaseId")
    return value if isinstance(value, int) else None


def created(node: dict) -> str | None:
    value = node.get("createdAt")
    return value if isinstance(value, str) else None


class Ordered(Protocol):
    """What `later` orders: a check run's id or a commit status's creation time."""

    def __gt__(self, other: Self, /) -> bool: ...


def later[K: Ordered](at: K | None, held: K | None, failure: bool) -> bool:
    """Whether an entry at `at` replaces the one held at `held`: it is later,
    or unordered (None) while the held one is ordered, or tied with it and
    failed."""
    if at is None or held is None:
        return held is not None or (at is None and failure)
    return at > held or (at == held and failure)


def check_name(node: dict) -> str:
    """A check run's name or a commit status's context."""
    return node.get("name") or node.get("context") or "?"


def failed_checks(pr: dict, required: frozenset[str] | None = None) -> list[str]:
    """Names of the failed checks on the PR's head commit, from the GraphQL
    answer; only the required ones when `required` is given."""
    names = [check_name(node) for node in failed_contexts(pr)]
    return names if required is None else [name for name in names if name in required]


def cancelled_required(pr: dict, required: frozenset[str]) -> bool:
    """Whether a required check run on the PR's head ended canceled: maybe a
    job GitHub never started, which the run's jobs tell."""
    return any(node.get("conclusion") == "CANCELLED" and check_name(node) in required for node in newest_contexts(pr))


def review_findings(pr: dict, tested: str) -> list[str]:
    """Who left findings on the tested head: a review requesting changes, or a
    CodeRabbit review with an "Actionable comments" section."""
    found = []
    for review in (pr.get("reviews") or {}).get("nodes") or []:
        if ((review.get("commit") or {}).get("oid")) != tested:
            continue
        who = (review.get("author") or {}).get("login", "?")
        if review.get("state") == "CHANGES_REQUESTED" or ACTIONABLE in (review.get("body") or ""):
            found.append(who)
    return found


def judge_wait(pr: dict, tested: str, required: frozenset[str] | None = None) -> Wait:
    """The merge wait's verdict. Given the required check names, only a
    failed required check stops it (an optional one, Firefox or cargo-deny,
    can't hold the merge back); without them, any failed check does."""
    state = pr.get("state")
    if state == "MERGED":
        return Wait.MERGED
    if state == "CLOSED":
        return Wait.CLOSED
    if pr.get("headRefOid") != tested:
        return Wait.HEAD_MOVED
    if failed_checks(pr, required):
        return Wait.CHECK_FAILED
    if review_findings(pr, tested):
        return Wait.REVIEW_FINDINGS
    return Wait.KEEP_WAITING


class Review(enum.Enum):
    PENDING = "pending"
    CLEAN = "clean"
    FINDINGS = "findings"


def coderabbit_verdict(pr: dict, tested: str) -> Review:
    """CodeRabbit's verdict on the tested head: findings from a review on it,
    clean when its summary assessed that commit and found nothing actionable,
    else still pending."""
    if review_findings(pr, tested):
        return Review.FINDINGS
    for comment in (pr.get("comments") or {}).get("nodes") or []:
        if not ((comment.get("author") or {}).get("login") or "").startswith(CODERABBIT):
            continue
        body = comment.get("body") or ""
        assessed = ASSESSED.search(body)
        if assessed and assessed.group(1) == tested and NO_FINDINGS in body:
            return Review.CLEAN
    return Review.PENDING


def rate_limited_for(pr: dict, asked: str) -> int | None:
    """Minutes CodeRabbit said to wait when it refused the ask made at
    `asked` (an ISO time, UTC) for its rate limit; an hour when it named
    none. None when it didn't refuse."""
    for comment in (pr.get("comments") or {}).get("nodes") or []:
        if not ((comment.get("author") or {}).get("login") or "").startswith(CODERABBIT):
            continue
        body = comment.get("body") or ""
        if (comment.get("createdAt") or "") >= asked and RATE_LIMITED in body:
            wait = RATE_WAIT.search(body)
            return int(wait.group(1)) if wait else 60
    return None


def lanes(out: str) -> dict[str, str]:
    """`scripts/changed-paths.sh`'s `key=value` lines, as CI reads them."""
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def job_seconds(job: dict) -> float | None:
    """A job's wall-clock runner time (queue time excluded); None unless it
    has a start and an end that parse."""
    started, completed = job.get("started_at"), job.get("completed_at")
    if not isinstance(started, str) or not isinstance(completed, str):
        return None
    try:
        start = datetime.fromisoformat(started)
        end = datetime.fromisoformat(completed)
    except ValueError:
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    if end.tzinfo is None:
        end = end.replace(tzinfo=UTC)
    return max((end - start).total_seconds(), 0.0)


def runner_seconds(jobs: list[dict]) -> float:
    """Wall-clock runner time in the jobs that have both a start and an end:
    not GitHub's billed minutes, which round each job up."""
    return sum(s for s in map(job_seconds, jobs) if s is not None)


class MainCI(enum.Enum):
    PENDING = "pending"
    GREEN = "green"
    RED = "red"
    SUPERSEDED = "canceled by a later run"


def push_runs(runs: list[dict]) -> list[dict]:
    """The runs a push to main started. A scheduled run on the same commit (the
    weekly full mutation run, nine hours of shards) says nothing about whether
    the next PR can build on it."""
    return [r for r in runs if r.get("event") != "schedule"]


def judge_main(runs: list[dict]) -> MainCI:
    """CI's verdict on one main commit; the newest attempt a push started
    counts. No such run yet is pending."""
    runs = push_runs(runs)
    if not runs:
        return MainCI.PENDING
    newest = max(runs, key=lambda r: r.get("databaseId") or 0)
    if newest.get("status") != "completed":
        return MainCI.PENDING
    conclusion = (newest.get("conclusion") or "").upper()
    if conclusion == "SUCCESS":
        return MainCI.GREEN
    if conclusion == "CANCELLED":
        return MainCI.SUPERSEDED
    return MainCI.RED


# Failed jobs never reported as optional failures (a scheduled job sharing the workflow).
IGNORED_JOBS = CONFIG.ignored_job_prefixes
# The required checks the CI workflow's own jobs report, each with the start
# of the names of the jobs it needs (`needs:` in the workflow). A job that
# `needs` others is listed only once they finish, so an aggregate with its
# shards still running isn't in the jobs list yet; its feeders gate in its
# place. The names are pinned by the ruleset, so they don't drift. Other
# required checks (red-first, the title) are other workflows' and never in a
# CI run. `CI_SHARDS` are the feeders whose drop excuses the aggregate's failure.
# Required checks another workflow reports (a title check, red-first): never
# in a CI run, so never waited for there. Every other required check is the
# CI workflow's, and a run is green only once it is listed and passed.
OTHER_WORKFLOW_CHECKS = CONFIG.other_workflow_checks
CI_FEEDERS: dict[str, tuple[str, ...]] = {check: f.needs + f.shards for check, f in CONFIG.feeders.items()}
CI_SHARDS: dict[str, tuple[str, ...]] = {check: f.shards for check, f in CONFIG.feeders.items()}
# The steps that must have run and passed in a pull request's own CI run for
# it to prove a required check of the commit it merged as (`prove`); a check
# with none named is always waited for on main.
PROOF_STEPS = CONFIG.proof_steps
# GitHub gives a run's jobs this many to a page, and the train reads one: a
# list this long may leave jobs out, so it proves nothing.
JOBS_PAGE = 100
# How long before a CI run was made its pull request's base must have last
# changed: a run GitHub makes late may still be of the base before the change.
# The timeline's base names can't replace it: they tell the base when the run
# was made, not when the push that caused it came.
RETARGET_MARGIN = timedelta(minutes=10)
# How long before the merge a check may have finished and still prove it: an
# older one ran on another runner image, other downloads and another date.
PROOF_AGE = timedelta(hours=24)
# Part of the annotation GitHub puts on a job it canceled unstarted, for want
# of a runner (scripts/rerun-never-started.ts's NOT_ACQUIRED).
NOT_ACQUIRED = "not acquired by Runner"
# Reruns of one CI run for a required job GitHub never started: once for any
# reason; for want of a runner (GitHub out of macOS arm64 capacity on
# 2026-12-16), up to CAPACITY_RERUNS times, each after the next wait here.
ORDINARY_RERUNS = 1
CAPACITY_RERUNS = 5
CAPACITY_BACKOFF_MIN = (5, 10, 20, 40, 60)
# A job still queued this long has no runner coming (started macOS jobs
# queued 23 min at p99 in the 2026-12 audit; GitHub drops one at 15 to 32).
QUEUED_LIMIT_S = 25 * 60
FAILED_JOB = {"failure", "timed_out", "startup_failure"}
PASSED_JOB = {"success", "skipped", "neutral"}
OPTIONAL_FAILURES = SCRATCH / "state" / "main-optional-failures.log"


def parse_required(rules: object) -> frozenset[str]:
    """The required check names in `GET /repos/{o}/{r}/rules/branches/{base}`'s
    answer; empty when it holds none or isn't a list of rules."""
    names: set[str] = set()
    for rule in rules if isinstance(rules, list) else []:
        if isinstance(rule, dict) and rule.get("type") == "required_status_checks":
            for check in (rule.get("parameters") or {}).get("required_status_checks") or []:
                if check.get("context"):
                    names.add(check["context"])
    return frozenset(names)


def gates(name: str, required: frozenset[str]) -> bool:
    """Whether a CI job's result decides a required check: it is one, or a
    required aggregate needs it."""
    if name in required:
        return True
    return any(
        name.startswith(prefix) for check, prefixes in CI_FEEDERS.items() if check in required for prefix in prefixes
    )


def never_started(job: dict, not_acquired: set[int], now: float) -> bool:
    """A job GitHub never gave a runner: canceled with no runner and no step
    under GitHub's not-acquired annotation (`not_acquired` holds those job
    ids), or still queued, runnerless, `QUEUED_LIMIT_S` after it was made."""
    if (job.get("conclusion") or "").lower() == "cancelled":
        return job.get("id") in not_acquired and not job.get("runner_name") and not job.get("steps")
    if job.get("status") == "queued" and not job.get("runner_name"):
        try:
            made = datetime.fromisoformat(job.get("created_at") or "").timestamp()
        except ValueError:
            return False
        return now - made >= QUEUED_LIMIT_S
    return False


def dropped_candidates(jobs: list[dict], required: frozenset[str]) -> list[int]:
    """Ids of the gating jobs canceled with no runner and no step, whose
    annotations say whether GitHub never started them."""
    return [
        j["id"]
        for j in jobs
        if "id" in j
        and gates(j.get("name") or "", required)
        and (j.get("conclusion") or "").lower() == "cancelled"
        and not j.get("runner_name")
        and not j.get("steps")
    ]


@dataclass(frozen=True)
class JobsVerdict:
    """A CI run's verdict from its jobs, for gating: `ci` over the required
    checks alone; `dropped` names the gating jobs GitHub never started (each
    needs a rerun, so the verdict waits); `optional_failures` the failed jobs
    no required check needs, which never stop the train; `attempt` the run
    attempt the jobs belong to; `capacity` the (job, runner label) pairs when
    every job GitHub never started was canceled for want of a runner;
    `unfinished` the required checks a pending verdict waits for, when a
    proof may stand in for them (`unfinished_checks`)."""

    ci: MainCI
    dropped: tuple[str, ...] = ()
    optional_failures: tuple[str, ...] = ()
    attempt: int = 0
    capacity: tuple[tuple[str, str], ...] = ()
    unfinished: tuple[str, ...] = ()


def job_passed(job: dict) -> bool:
    return job.get("status") == "completed" and str(job.get("conclusion")).lower() in PASSED_JOB


def unfinished_checks(
    jobs: list[dict], gating: list[dict], required: frozenset[str], dropped: tuple[str, ...], missing: list[str]
) -> tuple[str, ...]:
    """The required checks of a CI run that hasn't failed whose own job, or
    one they need, is unfinished, was never started (`dropped`) or is still
    to be listed (`missing`); `gating` are the `jobs` that decide a required
    check. None when one of those ended any other way without passing (a job
    past its time limit ends canceled) or when jobs may be missing from the
    list: then only the run itself can tell."""
    waiting = {str(j.get("name")): j.get("status") for j in gating if not job_passed(j)}
    ended = any(status == "completed" and name not in dropped for name, status in waiting.items())
    if ended or len(jobs) >= JOBS_PAGE:
        return ()
    return tuple(
        check
        for check in sorted(required - OTHER_WORKFLOW_CHECKS)
        if check in missing or any(name == check or name.startswith(CI_FEEDERS.get(check, ())) for name in waiting)
    )


def judge_jobs(
    jobs: list[dict],
    required: frozenset[str] = REQUIRED_FALLBACK,
    not_acquired: frozenset[int] | set[int] = frozenset(),
    now: float = 0.0,
    run_done: bool = False,
) -> JobsVerdict:
    """A CI run's verdict from its jobs (the REST jobs API's fields): only the
    required checks and the jobs they need count. A required aggregate whose
    shard GitHub dropped fails for that alone, so it counts as dropped too,
    not red (rerun-never-started.ts's excuse). A required check ci.yml reports
    that isn't listed yet waits, unless the run is done and it never will be."""
    gating = [j for j in jobs if gates(j.get("name") or "", required)]
    unstarted = [j for j in gating if never_started(j, set(not_acquired), now)]
    dropped = [j.get("name") or "?" for j in unstarted]
    no_runner = tuple(
        (j.get("name") or "?", "/".join(j.get("labels") or []) or "hosted")
        for j in unstarted
        if (j.get("conclusion") or "").lower() == "cancelled"
    )
    capacity = no_runner if len(no_runner) == len(unstarted) else ()
    optional_failures = tuple(
        j.get("name") or "?"
        for j in jobs
        if not gates(j.get("name") or "", required)
        and not (j.get("name") or "").startswith(IGNORED_JOBS)
        and (j.get("conclusion") or "").lower() in FAILED_JOB
    )

    def excused(job: dict) -> bool:
        prefixes = CI_SHARDS.get(job.get("name"), ())
        return any(name.startswith(prefix) for name in dropped for prefix in prefixes)

    attempt = max((j.get("run_attempt") or 0 for j in jobs), default=0)
    failing = [j for j in gating if (j.get("conclusion") or "").lower() in FAILED_JOB]
    if any(not excused(j) for j in failing):
        return JobsVerdict(MainCI.RED, tuple(dropped), optional_failures, attempt)
    dropped_all = tuple(dict.fromkeys([*dropped, *(str(j.get("name")) for j in failing)]))
    listed = {j.get("name") for j in jobs}
    # Of a run that ended, no more jobs are to come.
    missing = [] if run_done else [n for n in required if n not in OTHER_WORKFLOW_CHECKS and n not in listed]
    unfinished = unfinished_checks(jobs, gating, required, dropped_all, missing)
    if dropped_all:
        return JobsVerdict(MainCI.PENDING, dropped_all, optional_failures, attempt, capacity, unfinished)
    if gating and all(map(job_passed, gating)) and not missing:
        return JobsVerdict(MainCI.GREEN, (), optional_failures, attempt)
    return JobsVerdict(MainCI.PENDING, (), optional_failures, attempt, unfinished=unfinished)


@dataclass(frozen=True)
class Evidence:
    """What was read about a `commit` on main that may prove its checks:
    every PR GitHub gives for it (`prs`), its `parents` and `tree`, the PR's
    head's tree, whether that head `contains` the commit's parent, every PR
    whose head was the same branch, the CI runs on that head and the newest
    one's jobs. What wasn't read keeps its default, which proves nothing."""

    commit: str
    prs: Sequence[dict] = ()
    parents: Sequence[str] = ()
    tree: str = ""
    head_tree: str = ""
    contains: bool = False
    branch_prs: Sequence[dict] = ()
    runs: Sequence[dict] = ()
    jobs: Sequence[dict] = ()


@dataclass(frozen=True)
class Proof:
    """A required `check` of a main commit that needn't run there: `pr`,
    which merged as the commit, passed it on the same files in CI run `run`.
    `parent` is the commit before, which main's own CI must have passed."""

    check: str
    pr: int
    run: int
    parent: str


def part(row: dict, key: str) -> dict:
    """The object under `key` in a GitHub answer; an empty one for anything else."""
    value = row.get(key)
    return value if isinstance(value, dict) else {}


def moment(value: object) -> datetime | None:
    """A time GitHub gave, with its zone; None for anything else."""
    try:
        at = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None
    return at if at is not None and at.tzinfo is not None else None


def only_pr(prs: Sequence[dict]) -> dict:
    """The one PR of a commit; an empty one when there isn't exactly one, numbered."""
    return prs[0] if len(prs) == 1 and isinstance(prs[0].get("number"), int) else {}


def newest_run(runs: Sequence[dict]) -> dict:
    """The run GitHub made last; an empty one when there is none."""
    return max((r for r in runs if isinstance(r.get("id"), int)), key=lambda r: r["id"], default={})


def based_on_main(pr: dict, run: dict) -> bool:
    """Whether `pr`, which merged into main, was based on main when its CI
    run was made. The run doesn't say: GitHub gives its PRs with the base
    they have now, and none once they closed. So every change of the PR's
    base must come before the run, by RETARGET_MARGIN at least."""
    made = moment(run.get("created_at"))
    timeline = part(pr, "timelineItems")
    changes = listed(timeline.get("nodes"))
    if made is None or changes is None or part(timeline, "pageInfo").get("hasPreviousPage") is not False:
        return False
    return all((at := moment(change.get("createdAt"))) and made - at >= RETARGET_MARGIN for change in changes)


def unproven(found: Evidence) -> str | None:
    """Why the CI run of the PR that merged as a main commit says nothing
    about that commit: it must be the one PR's merge commit, with one parent
    its head contains and its head's own files, and the run the PR's own, on
    that head, against main. None when all of it holds."""
    pr, run = only_pr(found.prs), newest_run(found.runs)
    number, head, name = pr.get("number"), pr.get("headRefOid"), f"#{pr.get('number')}"
    facts = (
        (pr, "it isn't the merge of one pull request"),
        (
            pr.get("state") == "MERGED" and part(pr, "mergeCommit").get("oid") == found.commit,
            f"it isn't {name}'s merge commit",
        ),
        (pr.get("baseRefName") == MAIN, f"{name} didn't merge into {MAIN}"),
        (pr.get("isCrossRepository") is False, f"{name} comes from a fork"),
        (len(found.parents) == 1, "it hasn't one parent"),
        (found.contains, f"{name}'s head lacks the main it merged onto"),
        (found.tree and found.tree == found.head_tree, f"main's files differ from {name}'s head"),
        # A run names its branch, not its PR, once the PR closed.
        ([p.get("number") for p in found.branch_prs] == [number], f"another pull request had {name}'s branch"),
        (run, f"{name} has no CI run on its head"),
        (
            run.get("event") == "pull_request"
            and run.get("head_sha") == head
            and run.get("head_branch") == pr.get("headRefName")
            and str(part(run, "head_repository").get("full_name")).casefold() == CONFIG.repo.casefold(),
            f"run {run.get('id')} isn't {name}'s CI run on its head",
        ),
        (
            based_on_main(pr, run),
            f"whether {name} was based on {MAIN} when run {run.get('id')} began can't be told",
        ),
    )
    return next((why for holds, why in facts if not holds), None)


def job_unproven(
    jobs: Sequence[dict], run: int, check: str, steps: tuple[str, ...], merged: datetime | None
) -> str | None:
    """Why the jobs of CI run `run` (its newest attempt's, where a rerun of
    the failed ones carries the others over) don't show that `check` passed
    and really ran: its one job passed, each of `steps` ran and passed in it
    (every step of that name), and every job it needs passed rather than
    skipped, all of them within PROOF_AGE before the PR `merged`. None when
    they do."""
    if len(jobs) >= JOBS_PAGE:
        return f"run {run} has more jobs than GitHub lists at once"
    found = [j for j in jobs if j.get("name") == check]
    if len(found) != 1 or not succeeded(found):
        return f"{check} didn't pass in run {run}"
    ran = listed(found[0].get("steps")) or []
    for name in steps:
        if not succeeded([s for s in ran if s.get("name") == name]):
            return f"{check} didn't run the step {name!r} in run {run}"
    for prefix in CI_FEEDERS.get(check, ()):
        needed = [j for j in jobs if str(j.get("name")).startswith(prefix)]
        if not succeeded(needed):
            return f"a job {check} needs didn't pass in run {run}"
        found += needed
    ends = [moment(j.get("completed_at")) for j in found]
    if not all(merged and end and end <= merged <= end + PROOF_AGE for end in ends):
        return f"{check} didn't finish in run {run} within the 24 h before the merge"
    return None


def succeeded(ran: list[dict]) -> bool:
    """Whether there is a job (or a step) here and each ended in success: a
    skipped one ran nothing."""
    return bool(ran) and all(r.get("status") == "completed" and r.get("conclusion") == "success" for r in ran)


def prove(found: Evidence, check: str, steps: tuple[str, ...]) -> Proof | str:
    """The proof that main's commit needn't run `check`, or why there is
    none. Not proven unless every fact was read and holds."""
    if not steps:
        return f"[ci.proof_steps] names no step of {check}"
    why = unproven(found)
    if why:
        return why
    pr, run = only_pr(found.prs), newest_run(found.runs)["id"]
    return job_unproven(found.jobs, run, check, steps, moment(pr.get("mergedAt"))) or Proof(
        check, pr["number"], run, found.parents[0]
    )


class Rerun(enum.Enum):
    WAIT = "wait for the run to end"
    RERUN = "rerun the failed jobs"
    SEEN = "the rerun hasn't shown yet"
    STOP = "dropped again after the train's last rerun"


def rerun_step(run_done: bool, attempt: int, reran_attempt: int | None, reruns_left: int) -> Rerun:
    """What to do about a required job GitHub never started, in a run at
    `attempt`: GitHub reruns only a finished run; `reran_attempt` is the
    attempt the train last reran (None if none), and a drop in a later
    attempt reruns again while `reruns_left` allows, else stops the train
    rather than wait out the deadline."""
    if reran_attempt is not None and not (attempt > reran_attempt and run_done):
        return Rerun.SEEN
    if not run_done:
        return Rerun.WAIT
    return Rerun.RERUN if reran_attempt is None or reruns_left > 0 else Rerun.STOP


def record_optional_failures(log: Path, day: str, sha: str, names: tuple[str, ...]) -> list[str]:
    """Append each failed optional job to `log` for the human to file, at most
    once per job name per day (`day` is YYYY-MM-DD); the names appended."""
    seen: set[tuple[str, str]] = set()
    if log.exists():
        for line in log.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                seen.add((parts[0], parts[1]))
    fresh = [name for name in dict.fromkeys(names) if (day, name) not in seen]
    if fresh:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            for name in fresh:
                f.write(f"{day}\t{name}\t{sha}\n")
    return fresh


def safe_name(branch: str) -> str:
    """A bundle's file name for a branch: `feat/x-y` → `feat_x-y`."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", branch)


def summary(log: str) -> str:
    lines = [line.strip() for line in log.splitlines() if "tests run" in line or "scenarios (" in line]
    return " | ".join(lines[-2:]) or "no summary line"


def nodes(connection: dict | None) -> list[dict]:
    """A GraphQL connection's nodes; none when it is null."""
    return (connection or {}).get("nodes") or []


def label_names(pr: dict) -> set[str]:
    """The label names of a PR as `gh pr list/view --json labels` gives them."""
    return {label.get("name", "") for label in pr.get("labels") or []}


@dataclass(frozen=True)
class Slots:
    """The open PRs against the limit: the counted ones, the parked ones, the
    parked groups (PR numbers, each group sorted) and the slots left."""

    counted: tuple[dict, ...]
    parked: tuple[dict, ...]
    groups: tuple[tuple[int, ...], ...]
    free: int

    @property
    def too_many_parked(self) -> bool:
        return len(self.groups) > 1


def pr_slots(prs: list[dict]) -> Slots:
    """Every open PR counts but a parked one; drafts count too."""
    counted = tuple(pr for pr in prs if PARKED not in label_names(pr))
    parked = tuple(pr for pr in prs if PARKED in label_names(pr))
    return Slots(counted, parked, parked_groups(parked), max(0, SLOT_LIMIT - len(counted)))


def parked_groups(parked: tuple[dict, ...]) -> tuple[tuple[int, ...], ...]:
    """Parked PRs that stack form one group: one's base is another's branch, or
    its description's first line says "stacked on #N" (development.md §13.8;
    `just check-pr-title` refuses it in a title) with N another's number or the
    same N as another's."""
    root = {pr["number"]: pr["number"] for pr in parked}

    def find(n: int) -> int:
        while root[n] != n:
            n = root[n]
        return n

    def join(a: int, b: int) -> None:
        root[find(a)] = find(b)

    by_branch = {pr.get("headRefName"): pr["number"] for pr in parked}
    first_on: dict[int, int] = {}
    for pr in parked:
        n = pr["number"]
        below = by_branch.get(pr.get("baseRefName"))
        if below is not None:
            join(n, below)
        stacked = STACKED_ON.search(((pr.get("body") or "").splitlines() or [""])[0])
        if stacked:
            on = int(stacked.group(1))
            if on in root:
                join(n, on)
            join(n, first_on.setdefault(on, n))
    groups: dict[int, list[int]] = {}
    for n in root:
        groups.setdefault(find(n), []).append(n)
    return tuple(sorted(tuple(sorted(group)) for group in groups.values()))


def named(prs: tuple[dict, ...]) -> str:
    return "; ".join(f"#{pr['number']} {pr.get('title', '')}" for pr in prs) or "none"


def refusal(prs: list[dict], pr: dict) -> str | None:
    """Why `pr`, opened beside the open PRs (replacing its own entry, if any),
    breaks the limit: a counted PR needs a free slot, a parked one must join
    the parked group or be the first. None when it fits."""
    others = [p for p in prs if p.get("number") != pr.get("number")]
    before, after = pr_slots(others), pr_slots([*others, pr])
    if PARKED in label_names(pr):
        if len(after.groups) > max(1, len(before.groups)):
            groups = ", ".join(" ".join(f"#{n}" for n in group) for group in before.groups)
            return f"a parked group is already open: {groups}"
        return None
    if len(after.counted) > SLOT_LIMIT:
        return f"slots full ({len(before.counted)} of {SLOT_LIMIT}): {named(before.counted)}"
    return None


def unread(repo: dict, seen: set[str]) -> tuple[list[str], set[str]]:
    """Lines for the reviews and failed required checks on the open PRs that
    `seen` doesn't hold yet, and the ids of all of them (the next `seen`)."""
    required = required_checks(repo)
    lines: list[str] = []
    present: set[str] = set()
    for pr in nodes(repo.get("pullRequests")):
        number = pr.get("number")
        for review in nodes(pr.get("reviews")):
            if review.get("state") == "PENDING":  # a draft review only its author sees
                continue
            present.add(review.get("id", ""))
            if review.get("id") not in seen:
                who = (review.get("author") or {}).get("login", "?")
                lines.append(f"unread review on #{number} by {who} ({review.get('state')})")
        for check in failed_contexts(pr):
            name = check_name(check)
            if name not in required:
                continue
            present.add(check.get("id", ""))
            if check.get("id") not in seen:
                lines.append(f"#{number} check failed: {name}")
    return lines, present


def required_checks(repo: dict) -> set[str]:
    """The check names the repository's active rulesets require."""
    names: set[str] = set()
    for ruleset in nodes(repo.get("rulesets")):
        if ruleset.get("enforcement") != "ACTIVE":
            continue
        for rule in nodes(ruleset.get("rules")):
            for check in (rule.get("parameters") or {}).get("requiredStatusChecks") or []:
                names.add(check.get("context", ""))
    return names


# --- the train ----------------------------------------------------------------


OPEN_PRS_FIELDS = "number,title,body,isDraft,baseRefName,headRefName,labels,autoMergeRequest"


def open_prs() -> list[dict] | None:
    """Every open PR with what the slot count needs; None on a gh error."""
    answer = gh_json("pr", "list", "--state", "open", "--limit", "200", "--json", OPEN_PRS_FIELDS)
    return answer if isinstance(answer, list) else None


def unpark(pr: int) -> None:
    """Take a parked PR into the train: counted, it must fit a free slot; then
    it loses the label, before anything rebases or pushes it. Checked before
    the label goes, so a refusal leaves the PR parked and the count in bounds.
    A failed read of the open PRs is read again (`read_retrying`)."""
    prs = read_retrying("the open PRs", open_prs, then=f"; #{pr} stays parked")
    mine = next((p for p in prs if p.get("number") == pr), None)
    if mine is None:
        raise Stop(f"#{pr}: not among the open PRs")
    counted = {**mine, "labels": [label for label in mine.get("labels") or [] if label.get("name") != PARKED]}
    reason = refusal(prs, counted)
    if reason:
        raise Stop(f"{reason}; #{pr} stays parked")
    run("gh", "pr", "edit", str(pr), "--remove-label", PARKED)
    say(f"#{pr} unparked")


WATCH_QUERY = """
query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    rulesets(first: 20) { nodes { enforcement rules(first: 50) { nodes { type parameters {
      ... on RequiredStatusChecksParameters { requiredStatusChecks { context } }
    } } } } }
    pullRequests(states: OPEN, first: 100) { nodes {
      number
      reviews(last: 50) { nodes { id author { login } state } }
      commits(last: 1) { nodes { commit { statusCheckRollup { contexts(first: 100) { nodes {
        ... on CheckRun { id name conclusion databaseId }
        ... on StatusContext { id context state createdAt }
      } } } } } }
    } }
  }
}"""
watched_at = float("-inf")


def watch() -> None:
    """Say each review and failed required check on any open PR, parked ones
    too, not said before; at most once a minute, in one GraphQL call. What was
    said is kept in WATCH_STATE; a gh error skips the round."""
    global watched_at
    if time.monotonic() - watched_at < WATCH_EVERY_S:
        return
    watched_at = time.monotonic()
    answer = gh_json("api", "graphql", "-f", f"query={WATCH_QUERY}", "-F", f"owner={REPO[0]}", "-F", f"name={REPO[1]}")
    repo = ((answer if isinstance(answer, dict) else {}).get("data") or {}).get("repository")
    if repo is None:
        return
    try:
        seen = set(json.loads(WATCH_STATE.read_text()).get("seen") or [])
    except FileNotFoundError:
        seen = set()
    lines, present = unread(repo, seen)
    WATCH_STATE.parent.mkdir(parents=True, exist_ok=True)
    fresh = WATCH_STATE.with_suffix(".tmp")
    fresh.write_text(json.dumps({"seen": sorted(present)}, indent=1) + "\n")
    fresh.replace(WATCH_STATE)
    for line in lines:
        say(line)


def ref_id(listing: str, branch: str) -> str | None:
    """`branch`'s commit in `git ls-remote origin refs/heads/<branch>`'s
    output, which lists every ref whose name ends in the pattern
    (a/refs/heads/<branch> too): only the line naming the ref exactly."""
    ref = f"\trefs/heads/{branch}"
    for line in listing.splitlines():
        if line.endswith(ref):
            return line.removesuffix(ref) or None
    return None


def remote_head(wt: Path, branch: str) -> str:
    listing = run(
        "git",
        "ls-remote",
        "origin",
        f"refs/heads/{branch}",  # pragma: no mutate (only narrows the listing: ref_id picks the exact ref from any)
        cwd=wt,
    )
    return ref_id(listing, branch) or ""


@dataclass(frozen=True)
class BusyProcess:
    """A process `BUSY` matches: its PID, its command line (cut to
    BUSY_COMMAND_CHARS) and its working folder, None when it can't be read."""

    pid: int
    command: str
    cwd: Path | None


def busy_processes() -> list[BusyProcess]:
    """Every process `BUSY` matches (pgrep -f), with its command line and
    folder. One that ended between pgrep's listing and ps's read (ps prints
    nothing) isn't listed."""
    listed = subprocess.run(
        ("pgrep", "-f", BUSY), capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False
    )
    found = []
    for line in listed.stdout.split():
        if not line.isdigit():
            continue
        shown = subprocess.run(
            ("ps", "-o", "command=", "-p", line), capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False
        )
        command = shown.stdout.strip()
        if command:
            found.append(BusyProcess(int(line), command[:BUSY_COMMAND_CHARS], process_cwd(int(line))))
    return found


def process_cwd(pid: int) -> Path | None:
    """A process's working folder: /proc on Linux, lsof elsewhere (macOS has
    no /proc). None when it can't be read: the process ended, another user
    owns it, or lsof is missing."""
    if sys.platform == "linux":
        try:
            return Path(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            return None
    try:
        listed = subprocess.run(
            # -b: never stat a mount that may hang (an NFS one); -w: no
            # warnings about what -b skipped. The timeout bounds the rest.
            ("lsof", "-b", "-w", "-a", "-d", "cwd", "-p", str(pid), "-Fn"),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
            timeout=BUSY_READ_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    # -Fn prints one field per line, each led by its kind: `n` is the name.
    for line in listed.stdout.splitlines():
        if line.startswith("n"):
            return Path(line.removeprefix("n"))
    return None


def identity(folder: Path) -> tuple[int, int] | None:
    """A folder's file identity (device, inode), None when it can't be read."""
    try:
        found = folder.stat()
    except OSError:
        return None
    return found.st_dev, found.st_ino


def in_repository(cwd: Path) -> bool:
    """Whether a folder is in this train's repository: it or a folder above
    it is the configured checkout or its worktrees folder, by file identity,
    not spelling: a symlink, macOS's /tmp (/private/tmp) and a root
    configured in another case on a case-insensitive file system all match.
    A folder that no longer exists (/proc's `<path> (deleted)`) is judged by
    the folders above it."""
    roots = {identity(ROOT), identity(WORKTREES)} - {None}
    return any(identity(folder) in roots for folder in (cwd, *cwd.parents))


def lineage() -> set[int]:
    """This process and its ancestors up to init (`ps -o ppid=`): a wrapper
    such as `bash -c 'just quick-ci && merge-train run …'` matches the busy
    pattern for as long as the train runs, and must never hold it. Ends where
    ps names no parent, or at a PID already met."""
    found: set[int] = set()
    pid = os.getpid()
    while pid > 1 and pid not in found:
        found.add(pid)
        shown = subprocess.run(
            ("ps", "-o", "ppid=", "-p", str(pid)), capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False
        )
        parent = shown.stdout.strip()
        if not parent.isdigit():
            return found
        pid = int(parent)
    return found


def whole_minutes(seconds: float) -> str:
    minutes = int(seconds) // 60
    return f"{minutes} min" if minutes else "less than a minute"


def wait_idle(tell=None) -> None:
    """Wait while a heavy check (`BUSY`) runs in this repository (#87): a
    train once waited 20+ min, silent, on another project's `just mutants`.
    It says what it waits for when the wait starts, every BUSY_SAY_S while it
    lasts (past BUSY_CAP_S, that the check may have hung), and when it ends.

    The train's own process and its ancestors (`lineage`) never hold it. A
    match whose folder can't be read is said once per wait and not waited for:
    counting it would hold the train, maybe for hours, on a process it can't
    place (one that ended since pgrep listed it, or another user's); the cost
    is a gate that may run beside a heavy check it couldn't place, which
    slows the gate but can't make it pass."""
    tell = tell or say
    if not BUSY:
        return
    started: float | None = None
    said_at: float  # set with `started`, when the wait starts
    unread: set[int] = set()
    own = lineage()
    while True:
        holding = []
        for found in busy_processes():
            if found.pid in own:
                continue
            if found.cwd is None:
                if found.pid not in unread:
                    unread.add(found.pid)
                    tell(
                        f"can't read the working folder of pid {found.pid} ({found.command}), "
                        "so the train doesn't wait for it"
                    )
            elif in_repository(found.cwd):
                holding.append(found)
        now = time.monotonic()
        if not holding:
            if started is not None:
                tell(f"no busy check left after {whole_minutes(now - started)}; going on")
            return
        names = ", ".join(f"{found.command} (pid {found.pid})" for found in holding)
        if started is None:
            started = said_at = now
            tell(f"waiting for a busy check in this repository to end: {names}")
        elif now - said_at >= BUSY_SAY_S:
            said_at = now
            hung = (
                f", past the {BUSY_CAP_S // 3600} h a check takes: stop it if it hung"
                if now - started >= BUSY_CAP_S
                else ""
            )
            tell(f"still waiting after {whole_minutes(now - started)} for {names}{hung}")
        time.sleep(BUSY_POLL_S)


def tag(pr: int | str) -> str:
    """`#N` for a PR, a batch's own label as it is."""
    return f"#{pr}" if isinstance(pr, int) else pr


def quick_ci(wt: Path, pr: int | str) -> None:
    log_path = SCRATCH / f"train-{pr}-qci.log"
    with heavy_lock(f"train.py quick-ci for {tag(pr)}"):
        quick_ci_locked(wt, pr, log_path)


def quick_ci_locked(wt: Path, pr: int | str, log_path: Path) -> None:
    wait_idle()
    with log_path.open("w") as log:
        code = subprocess.run(
            CONFIG.quick_gate,
            cwd=wt,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    text = log_path.read_text(errors="replace")
    if code == 0:
        say(f"{tag(pr)} {GATE}: {summary(text)}")
        return
    failures = [line for line in text.splitlines() if re.search(r"error(\[|:)|FAIL \[|failed", line)][:8]
    raise Stop(f"{tag(pr)} {GATE} failed (log {log_path}):\n  " + "\n  ".join(failures))


# The local gate's name in progress lines: its last word (`quick-ci` for `just quick-ci`).
GATE = CONFIG.quick_gate[-1]


def changed_lanes(wt: Path, base: str, head: str) -> dict[str, str]:
    """The changed-paths lanes between two commits; none when no command is configured."""
    return lanes(run(*CONFIG.changed_paths, base, head, cwd=wt)) if CONFIG.changed_paths else {}


def target_env(wt: Path) -> None:
    """Point the configured build-output variable at the worktree's own folder."""
    if CONFIG.target_env:
        os.environ[CONFIG.target_env] = str(wt / "target")


def docs_checks(wt: Path, pr: int | str) -> None:
    """What CI runs on a docs-only PR, in its order, instead of quick-ci."""
    for check in DOCS_CHECKS:
        done = subprocess.run(check, cwd=wt, capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
        if done.returncode:
            raise Stop(f"{tag(pr)} {' '.join(check)} failed:\n  " + (done.stdout + done.stderr).strip()[-600:])
    say(f"{tag(pr)} docs-only: {len(DOCS_CHECKS)} docs checks passed")


def main_rules() -> list | None:
    """`GET /repos/{o}/{r}/rules/branches/{base}`'s answer, a list of rules;
    None on a failed read or an answer that isn't a list."""
    answer = gh_json("api", f"repos/{'/'.join(REPO)}/rules/branches/{MAIN}")
    return answer if isinstance(answer, list) else None


_required: frozenset[str] | None = None


def required_names() -> frozenset[str]:
    """The required check names, read from GitHub once per run; the
    configuration's list when the rules API answers with none, and a stop
    when that is empty too (with no required check, no failure would count).
    A failed read is read again (`read_retrying`), never "none", and isn't
    kept: a read that keeps failing stops the train."""
    global _required
    if _required is None:
        # Read first in `land`, before anything is pushed or armed; nothing
        # more is true of every caller.
        found = parse_required(read_retrying("main's rules", main_rules, then=""))
        if not found and not REQUIRED_FALLBACK:
            raise Stop(f"the rules API gave no required checks and {CONFIG.source} lists none in [ci] required")
        if not found:
            say(f"the rules API gave no required checks; using {CONFIG.source}'s list")
        _required = found or REQUIRED_FALLBACK
    return _required


@dataclass
class Reruns:
    """The train's reruns of one CI run: the attempt it last reran (None if
    none), how many for any reason and how many for want of a runner, and
    when (`time.monotonic()`) the next capacity rerun is due, once set."""

    attempt: int | None = None
    ordinary: int = 0
    capacity: int = 0
    due: float | None = None


_reruns: dict[int, Reruns] = {}  # run id → the train's reruns of it
_said: set[tuple[str, str]] = set()  # (commit, line) already said
# main's commits this train went past with their CI unfinished, on what their
# PRs' own runs prove (`go_past`); read again (`look_behind`) until each
# one's CI passes or stops the train.
_past: list[str] = []
_proofs: dict[tuple[str, str], Proof | str] = {}  # (commit, check) → its proof, or why there is none
# PRs whose auto-merge this train turned on and hasn't seen merge: `train_lock`
# turns each off on the train's way out (`disarm_left`), since an armed merge
# outlives the train.
_armed: set[int] = set()


def say_once(sha: str, text: str) -> None:
    if (sha, text) not in _said:
        _said.add((sha, text))
        say(text)


def listed(answer: object) -> list[dict] | None:
    """A gh answer that is a list of objects; None for any other (a failed read gives None)."""
    return answer if isinstance(answer, list) and all(isinstance(row, dict) for row in answer) else None


def run_jobs(run: dict, then: str, deadline_s: float = READ_DEADLINE_S) -> JobsVerdict | None:
    """The verdict on a CI run from its newest attempt's jobs, with the
    annotations of the gating jobs canceled unstarted read; None before
    GitHub lists any job. A failed read is read again (`read_jobs`, for
    `deadline_s`, `then` ending its stop)."""
    got = read_jobs(run, required_names(), then=then, deadline_s=deadline_s)
    return None if got is None else got[1]


def job_list(run_id: object) -> list | None:
    """A CI run's newest attempt's jobs as GitHub lists them, maybe none yet;
    None on a failed read."""
    answer = gh_json("api", f"repos/{'/'.join(REPO)}/actions/runs/{run_id}/jobs?per_page=100")
    return listed(answer.get("jobs")) if isinstance(answer, dict) else None


def read_jobs(
    run: dict, required: frozenset[str], *, then: str, deadline_s: float = READ_DEADLINE_S
) -> tuple[list[dict], JobsVerdict] | None:
    """A CI run's newest attempt's jobs and their verdict over `required`;
    None before GitHub lists any job. A failed read of the jobs, or of a
    dropped job's annotations (which tell a capacity drop from an ordinary
    one), is read again (`read_retrying`, for `deadline_s` each), never "no
    job" or "no notice": one that keeps failing stops the train, naming the
    read, `then` saying what the stop leaves true."""
    run_id = run.get("databaseId")
    jobs = read_retrying(f"the jobs of run {run_id}", lambda: job_list(run_id), deadline_s, then)
    if not jobs:
        return None
    not_acquired: set[int] = set()
    for job_id in dropped_candidates(jobs, required):
        notes = read_retrying(
            f"the annotations of job {job_id}",
            lambda job_id=job_id: listed(gh_json("api", f"repos/{'/'.join(REPO)}/check-runs/{job_id}/annotations")),
            deadline_s,
            then,
        )
        if any(NOT_ACQUIRED in str(n.get("message")) for n in notes):
            not_acquired.add(job_id)
    return jobs, judge_jobs(jobs, required, not_acquired, time.time(), run.get("status") == "completed")


def run_cost(run_id: int, ended: bool) -> RunCost:
    """What a run's jobs used, read once (`ended`: the run had completed).
    Unknown when the jobs can't be read; partial when the run hadn't ended,
    a job hadn't finished, or GitHub has more jobs than its one page."""
    answer = gh_json("api", f"repos/{'/'.join(REPO)}/actions/runs/{run_id}/jobs?per_page=100&filter=all")
    if not isinstance(answer, dict) or not isinstance(jobs := answer.get("jobs"), list):
        return RunCost(None, False)
    jobs = [j for j in jobs if isinstance(j, dict)]
    whole = answer.get("total_count") == len(jobs)
    timed = [job_seconds(j) for j in jobs]
    return RunCost(sum(s for s in timed if s is not None), ended and whole and None not in timed)


def rerun_dropped(run: dict, verdict: JobsVerdict, sha: str) -> float:
    """A required job GitHub never started: rerun the run's failed jobs
    (`gh run rerun --failed`) when the run is done and no rerun is under way
    (rerun-never-started.yml may have made one). Once for any reason, then a
    drop stops the train; for want of a runner, up to `CAPACITY_RERUNS`
    times, each after the next of `CAPACITY_BACKOFF_MIN`'s waits, then a
    drop stops it naming the capacity. The seconds of a wait it begins, to
    add to the caller's deadline; else 0."""
    run_id = run.get("databaseId") or 0
    names = ", ".join(verdict.dropped)
    reruns = _reruns.setdefault(run_id, Reruns())
    left = CAPACITY_RERUNS - reruns.capacity if verdict.capacity else ORDINARY_RERUNS - reruns.ordinary
    step = rerun_step(run.get("status") == "completed", verdict.attempt, reruns.attempt, left)
    if step is Rerun.WAIT:
        say_once(sha, f"GitHub hasn't started {names} on {sha[:9]}; rerun once the run ends")
        return 0.0
    if step is Rerun.SEEN:
        return 0.0
    labels = ", ".join(dict.fromkeys(label for _, label in verdict.capacity))
    jobs = ", ".join(name for name, _ in verdict.capacity)
    if step is Rerun.STOP:
        if verdict.capacity:
            raise Stop(
                f"GitHub still had no {labels} runner for {jobs} on {sha[:9]} after {CAPACITY_RERUNS} capacity "
                "reruns; rerun it by hand once GitHub has runners again"
            )
        raise Stop(f"GitHub again never started {names} on {sha[:9]} after the train's rerun; rerun it by hand")
    if verdict.capacity:
        if reruns.due is None:
            minutes = CAPACITY_BACKOFF_MIN[min(reruns.capacity, len(CAPACITY_BACKOFF_MIN) - 1)]
            reruns.due = time.monotonic() + minutes * 60
            say(
                f"GitHub had no {labels} runner for {jobs} on {sha[:9]} (capacity); "
                f"rerun {reruns.capacity + 1} of {CAPACITY_RERUNS} in {minutes} min"
            )
            return minutes * 60.0
        if time.monotonic() < reruns.due:
            return 0.0
        reruns.capacity += 1
        reruns.due = None
    else:
        reruns.ordinary += 1
    reruns.attempt = verdict.attempt
    try:
        done = subprocess.run(
            ("gh", "run", "rerun", str(run_id), "--failed"),
            env=gh_env(),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
            timeout=GH_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        say(f"`gh run rerun {run_id}` gave no answer in {GH_TIMEOUT_S:g} s; reading the run again")
        return 0.0
    if done.returncode:
        say(f"rerun of run {run_id} refused (maybe already rerun): {(done.stderr or done.stdout).strip()[-200:]}")
    else:
        say(f"GitHub never started {names} on {sha[:9]}; reran run {run_id}'s failed jobs")
    return 0.0


def note_optional(sha: str, verdict: JobsVerdict) -> None:
    """Say each failed optional job once, and log it for the human to file."""
    for name in verdict.optional_failures:
        say_once(sha, f"optional job failed on main's {sha[:9]}: {name} (not gating)")
    if verdict.optional_failures:
        record_optional_failures(OPTIONAL_FAILURES, time.strftime("%Y-%m-%d"), sha, verdict.optional_failures)


@dataclass(frozen=True)
class MainRun:
    """CI on one main commit: its verdict `ci`, its newest push run (empty
    before GitHub lists one) and the verdict on that run's jobs (None when
    they weren't needed, listed or read)."""

    ci: MainCI
    run: dict = field(default_factory=dict)
    jobs: JobsVerdict | None = None


def read_main(commit: str, then: str, deadline_s: float = READ_DEADLINE_S) -> MainRun:
    """CI on main's `commit` now. The jobs decide when they can be read: only
    the required checks gate, so an optional job running or failed doesn't
    hold the train; a failed one is said and logged. A jobs read that keeps
    failing for `deadline_s` stops, `then` saying what that leaves true."""
    runs = gh_json(
        "run",
        "list",
        "--branch",
        MAIN,
        "--commit",
        commit,
        "--workflow",
        CONFIG.workflow,
        "--json",
        "status,conclusion,databaseId,event",
    )
    pushed = push_runs(runs) if isinstance(runs, list) else []
    verdict = judge_main(pushed)
    newest = max(pushed, key=lambda r: r.get("databaseId") or 0, default={})
    if verdict not in {MainCI.PENDING, MainCI.RED} or not newest:
        return MainRun(verdict, newest)
    jobs = run_jobs(newest, then, deadline_s)
    if jobs is None:
        return MainRun(verdict, newest)
    note_optional(commit, jobs)
    return MainRun(jobs.ci, newest, jobs)


def glance_main(commit: str) -> MainRun:
    """`read_main`, each read tried once: pending, with no jobs, when one fails."""
    try:
        return read_main(commit, "", ONCE)  # pragma: no mutate (the stop is caught below, its message never read)
    except Stop:
        return MainRun(MainCI.PENDING)


MERGED_AS = """
query($owner: String!, $name: String!, $oid: GitObjectID!) {
  repository(owner: $owner, name: $name) {
    object(oid: $oid) {
      ... on Commit {
        associatedPullRequests(first: 2) { nodes {
          number state baseRefName headRefName headRefOid isCrossRepository mergedAt mergeCommit { oid }
          timelineItems(last: 100, itemTypes: [BASE_REF_CHANGED_EVENT, AUTOMATIC_BASE_CHANGE_SUCCEEDED_EVENT]) {
            pageInfo { hasPreviousPage }
            nodes {
              ... on BaseRefChangedEvent { createdAt }
              ... on AutomaticBaseChangeSucceededEvent { createdAt }
            }
          }
        } }
      }
    }
  }
}"""


def merged_prs(commit: str) -> list[dict] | None:
    """The PRs GitHub gives for a commit on main, each with what merged it
    and when its base changed; None on a failed read or another answer."""
    answer = gh_json(
        "api", "graphql", "-f", f"query={MERGED_AS}",
        "-F", f"owner={REPO[0]}", "-F", f"name={REPO[1]}", "-f", f"oid={commit}",
    )  # fmt: skip
    root = answer if isinstance(answer, dict) else {}
    found = part(part(part(root, "data"), "repository"), "object")
    return listed(part(found, "associatedPullRequests").get("nodes"))


def head_runs(head: str) -> list[dict] | None:
    """The CI runs pull requests started on `head`; None on a failed read or another answer."""
    answer = gh_json(
        "api",
        f"repos/{CONFIG.repo}/actions/workflows/{CONFIG.workflow_file}/runs"
        f"?head_sha={head}&event=pull_request&per_page=100",
    )
    return listed(answer.get("workflow_runs")) if isinstance(answer, dict) else None


def read_evidence(commit: str) -> Evidence | None:
    """What GitHub and git say about main's `commit` and the PR that merged
    as it, each read once; None when one failed, which is no proof. It has no
    runs while GitHub doesn't give the PR as merged, or a run on its head."""
    prs = merged_prs(commit)
    if prs is None:
        return None
    pr = only_pr(prs)
    head, branch = pr.get("headRefOid"), pr.get("headRefName")
    merged = part(pr, "mergeCommit").get("oid") == commit
    if not merged or not isinstance(head, str) or not isinstance(branch, str):
        return Evidence(commit, prs)
    same_branch, runs = branch_prs(branch, "all"), head_runs(head)
    if same_branch is None or runs is None:
        return None
    run_id = newest_run(runs).get("id")
    jobs = job_list(run_id) if run_id is not None else []
    if jobs is None:
        return None
    try:
        have(commit)
        have(head)
        parents = git("rev-list", "--parents", "-n", "1", commit).stdout.split()[1:]
        contains = bool(parents) and git("merge-base", "--is-ancestor", parents[0], head, check=False).returncode == 0
        tree, head_tree = (git("rev-parse", f"{sha}^{{tree}}").stdout.strip() for sha in (commit, head))
    except Stop:
        return None
    return Evidence(commit, prs, parents, tree, head_tree, contains, same_branch, runs, jobs)


def proofs_of(commit: str, checks: tuple[str, ...]) -> tuple[Proof, ...]:
    """The proof of each of `checks` on main's `commit`; none unless every
    one is proven, saying once why one isn't. Nothing is read when the
    configuration names no steps for one. An answer is kept, proven or not,
    once a run was found: a merged PR's files, run and steps don't change.
    Before that it is read again at the next look."""
    if not all(PROOF_STEPS.get(check) for check in checks):
        return ()
    answers = {check: _proofs.get((commit, check)) for check in checks}
    if None in answers.values():
        found = read_evidence(commit)
        if found is None:
            say_once(commit, f"couldn't read what may prove main's {commit[:9]}; the train waits for its CI")
            return ()
        answers = {check: prove(found, check, PROOF_STEPS[check]) for check in checks}
        if found.runs:
            _proofs.update({(commit, check): answer for check, answer in answers.items()})
    for check, answer in answers.items():
        if isinstance(answer, str):
            say_once(
                commit,
                f"{check} on main's {commit[:9]} isn't proven by its pull request, so the train waits for it: {answer}",
            )
            return ()
    return tuple(answer for answer in answers.values() if isinstance(answer, Proof))


def proven_past(base: str, main: MainRun) -> tuple[Proof, ...]:
    """The proof of every check main (its CI on `base` is `main`) hasn't
    finished, when the train may go past them; else none. A pull request
    proves its own merge only on top of the main before it, so main's own CI
    must have passed that commit: otherwise the train waits for `base`'s own,
    which tells whether a failure is still there."""
    proofs = proofs_of(base, main.jobs.unfinished) if main.jobs else ()
    if proofs and glance_main(proofs[0].parent).ci is not MainCI.GREEN:
        say_once(
            base,
            f"main's CI on {proofs[0].parent[:9]}, the commit before {base[:9]}, isn't known to have passed: "
            f"the train waits for {base[:9]}'s own",
        )
        return ()
    return proofs


def go_past(base: str, proofs: tuple[Proof, ...], pr: int) -> None:
    """Record that `pr` goes on with main's CI unfinished on `base`: said,
    kept for `look_behind`, and written to a receipt under state/receipts/
    naming each check and the run that proves it."""
    for proof in proofs:
        say(
            f"#{pr} doesn't wait for {proof.check} on main's {base[:9]}: "
            f"run {proof.run} of #{proof.pr} passed it on the same files"
        )
    _past.append(base)
    now = datetime.now().astimezone()
    path = RECEIPTS / f"{now:%Y%m%d-%H%M%S}-{base[:9]}-proven-{pr}.json"
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt = {
        "format": 1,
        "kind": "proven-checks",
        "pr": pr,
        "base": base,
        "at": now.isoformat(timespec="seconds"),
        "checks": [{"check": proof.check, "pr": proof.pr, "run": proof.run} for proof in proofs],
    }
    path.write_text(json.dumps(receipt) + "\n")
    say(f"receipt {path}")


def look_behind() -> bool:
    """Read main's CI again on each commit the train went past. One that
    passed is let go; one whose newest push run failed, or ended any other
    way (canceled, timed out), stops the train, but for a job GitHub never
    started, which is rerun (`rerun_dropped`). Whether each could be read:
    one that couldn't is unknown, and read again at the next look."""
    known = True
    for commit in _past.copy():
        main = glance_main(commit)
        ended = main.run.get("status") == "completed" and not (main.jobs and main.jobs.unfinished)
        if main.ci is MainCI.GREEN:
            _past.remove(commit)
            say(f"main's CI on {commit[:9]}, which the train went past, passed")
        elif main.ci is MainCI.RED or ended:
            _past.remove(commit)
            raise Stop(
                f"main's CI didn't pass on {commit[:9]}, which the train went past on its pull request's own checks; "
                "fix it or rerun it first"
            )
        elif main.jobs is None:
            known = False
        elif main.jobs.dropped:
            rerun_dropped(main.run, main.jobs, commit)
    return known


def know_behind(then: str) -> None:
    """`look_behind` before a merge is armed or made, when unknown isn't
    enough: a failed read is read again (`read_retrying`), and one that keeps
    failing stops the train, `then` saying what that leaves true."""
    read_retrying("main's CI on a commit the train went past", lambda: look_behind() or None, then=then)


def say_unfinished() -> None:
    """Name the main runs the train leaves unfinished as it ends: nothing of
    its own looks at them, or reruns a job GitHub never started, after that."""
    for commit in _past:
        say(
            f"main's CI on {commit[:9]} hadn't finished when the train ended: look at it "
            f"(`gh run list --commit {commit}`), "
            "and rerun it by hand if GitHub never starts a job (the train no longer does)"
        )


def await_main_green(base: str, pr: int, then: str = "", proofs: bool = True) -> None:
    """Wait for CI on the main commit this PR was tested on. A red main stops
    the train before another PR builds on it (rule 276), as soon as main
    shows it: a required check main hasn't finished isn't waited for when the
    PR that merged as the commit passed it on the same files (`proven_past`;
    a batch's combined tree, `proofs` False, always waits), so one more PR can
    land before a failure shows, and a commit gone past is read again here and
    until the next merge (`look_behind`). Only the required checks count, and a
    required job GitHub never started is rerun (`rerun_dropped`), a capacity
    wait pushing the deadline back by its length. Says once that it waits,
    and stops if the PR leaves OPEN meanwhile (merged by hand). A jobs read
    that keeps failing stops it, `then` saying what that leaves true (a
    batch's NOTHING_RED)."""
    deadline = time.monotonic() + MAIN_DEADLINE_S
    said = False
    while True:
        known = look_behind()
        main = read_main(base, then)
        if main.jobs is not None and main.jobs.dropped:
            deadline += rerun_dropped(main.run, main.jobs, base)
        if main.ci is MainCI.RED:
            raise Stop(f"main's CI failed on {base[:9]}, the base this PR was tested on; fix main first")
        if known and main.ci is MainCI.GREEN:
            return
        if known and main.ci is MainCI.SUPERSEDED:
            say(f"main's CI on {base[:9]} was canceled by a later run; going on")
            return
        if proofs and known and (proven := proven_past(base, main)):
            go_past(base, proven, pr)
            return
        if time.monotonic() > deadline:
            raise Stop(f"main's CI on {base[:9]} hasn't finished after {MAIN_DEADLINE_S // 60} min")
        if not said:
            say(f"#{pr} waits for main's CI on {base[:9]}")
            said = True
        state = (pr_state(pr) or {}).get("state")
        if state not in {None, "OPEN"}:
            raise Stop(f"#{pr} is {state.lower()} while the train waited for main's CI; nothing left to do")
        watch()
        time.sleep(POLL_S)


def pr_dropped(branch: str, tested: str) -> float | None:
    """A required check on the PR's head ended canceled or failed: if only
    jobs GitHub never started explain it (an aggregate fails when its shard
    was dropped), rerun the PR's CI run as on main and give the seconds to add
    to the deadline (`rerun_dropped`'s); else None. A failed read of the
    runs or their jobs is read again (`read_retrying`), never "not dropped":
    one that keeps failing stops the train, naming the read."""
    runs = read_retrying(f"the CI runs of {branch}", lambda: pr_runs(branch, tested), then="")
    if not runs:
        return None
    newest = max(runs, key=lambda r: r.get("databaseId") or 0)
    jobs = run_jobs(newest, "")
    if jobs is None or not jobs.dropped or jobs.ci is MainCI.RED:
        return None
    return rerun_dropped(newest, jobs, tested)


def pr_runs(branch: str, tested: str) -> list | None:
    """The CI runs on `branch` at `tested`; None on a failed read."""
    answer = gh_json(
        "run", "list", "--branch", branch, "--commit", tested, "--workflow", CONFIG.workflow,
        "--json", "status,conclusion,databaseId",
    )  # fmt: skip
    return listed(answer)


BRANCH_PR_FIELDS = "number,state,baseRefName,headRefOid,mergeCommit,labels,isCrossRepository,headRepositoryOwner"


def branch_prs(branch: str, state: str = "open") -> list[dict] | None:
    """The repository's own PRs in `state` whose head is `branch`. `gh pr list
    --head` matches a fork's branch of the same name too, so a PR from a
    fork, or from a head another owner holds, is left out (logins match in
    any case, as GitHub's do). None on a failed read or an answer that can't
    tell them apart (a PR without a number, the fork flag or the head's
    owner), so that only GitHub's own empty list means there is none."""
    answer = gh_json(
        "pr", "list", "--head", branch, "--state", state, "--limit", "200", "--json", BRANCH_PR_FIELDS
    )  # fmt: skip
    if not isinstance(answer, list) or not all(map(readable_branch_pr, answer)):
        return None
    owner = REPO[0].casefold()
    return [p for p in answer if not p["isCrossRepository"] and p["headRepositoryOwner"]["login"].casefold() == owner]


def readable_branch_pr(pr: object) -> bool:
    """Whether a `gh pr list` entry holds what `branch_prs` reads."""
    if not isinstance(pr, dict):
        return False
    head_owner = pr.get("headRepositoryOwner")
    return (
        isinstance(pr.get("number"), int)
        and isinstance(pr.get("isCrossRepository"), bool)
        and isinstance(head_owner, dict)
        and isinstance(head_owner.get("login"), str)
    )


class Landing(enum.StrEnum):
    """What `land` did with a worktree's PR, as a batch's receipt records it."""

    LANDED = "landed by the single-PR train (its own tree check)"
    OUTSIDE = "merged outside the train; skipped"
    EARLIER = "merged after an earlier train armed it (its tree checked); skipped"


def pr_for(name: str, branch: str, wt: Path) -> dict | Landing:
    """The one open PR for the worktree `name` (at `wt`)'s `branch`; when
    there is none, what `skip_merged_outside` made of its last PR. A failed
    read is read again (`read_retrying`), never "no open PR"; more than one
    stops the train."""
    prs = read_retrying(f"the open PR for {branch}", lambda: branch_prs(branch), then="; nothing was pushed or armed")
    if not prs:
        return skip_merged_outside(name, branch, wt)
    if len(prs) > 1:
        raise Stop(f"{name}: {len(prs)} open PRs for {branch}: {', '.join(f'#{p["number"]}' for p in prs)}")
    return prs[0]


def skip_merged_outside(name: str, branch: str, wt: Path) -> Landing:
    """The worktree `name` at `wt`, whose `branch` has no open PR, is
    cleaned up and skipped when the branch's last PR merged into main and
    the worktree's head is in the PR's merged head, so main holds everything
    the worktree does (#90). A squash merge's tree is main's tree then plus
    the PR's diff, never the head's own tree unless the PR was up to date,
    so the head is compared by ancestry, not by tree. A merged head the
    train itself admitted (an earlier train armed it, then died) gets the
    tree check `land` makes after its own merges. Anything else stops the
    train: a closed PR, no PR, a merge into another branch, commits the
    merged head lacks, or a merged head this checkout can't fetch."""
    prs = read_retrying(
        f"the last PR for {branch}", lambda: branch_prs(branch, "all"), then="; nothing was pushed or armed"
    )
    if not prs:
        raise Stop(f"{name}: no open PR for {branch}")
    last = max(prs, key=lambda pr: pr["number"])
    number, state = last["number"], last.get("state")
    if state != "MERGED":
        raise Stop(f"{name}: no open PR for {branch}; #{number} is {str(state).lower()}")
    if last.get("baseRefName") != MAIN:
        raise Stop(f"{name}: #{number} merged into {last.get('baseRefName')}, not {MAIN}")
    merged_head = last.get("headRefOid")
    if not isinstance(merged_head, str):
        raise Stop(f"{name}: #{number} merged, but GitHub gave no head for it")
    # GitHub serves a merged head by its id; a failed fetch leaves it unknown, which the check below says.
    git_call(("git", "fetch", "origin", merged_head), wt)
    head = run("git", "rev-parse", "HEAD", cwd=wt)
    ancestry = git_call(("git", "merge-base", "--is-ancestor", head, merged_head), wt).returncode
    if ancestry == 1:
        raise Stop(f"{name}: #{number} merged outside the train, but {name} holds commits it lacks")
    if ancestry:
        raise Stop(
            f"{name}: couldn't tell whether {name} holds commits #{number} lacks: {merged_head[:9]} is unknown here"
        )
    admitted = read_retrying(
        f"the admitted status of #{number}", lambda: train_admitted(merged_head), then="; nothing was pushed or armed"
    )
    if admitted:
        merge = (last.get("mergeCommit") or {}).get("oid")
        check_merged_tree(wt, number, merged_head, merge, None)
        say(f"skipping {name}: #{number} merged after an earlier train armed it")
        clean_up(wt, branch, number, merged_head)
        return Landing.EARLIER
    say(f"#{number} merged outside the train; skipping {name}")
    clean_up(wt, branch, number, merged_head)
    return Landing.OUTSIDE


def train_admitted(sha: str) -> bool | None:
    """Whether the newest `ADMITTED` status on `sha` is the train's
    `success`: the train armed that head. None on a failed read."""
    answer = gh_json("api", f"repos/{CONFIG.repo}/commits/{sha}/statuses?per_page=100")
    if not isinstance(answer, list):
        return None
    ours = [status for status in answer if isinstance(status, dict) and status.get("context") == ADMITTED]
    return bool(ours) and ours[0].get("state") == "success"


@dataclass
class Held:
    """The head a stop of `land` holds: GitHub's head of the PR, then the
    tested head once GitHub has it; None before the PR is known and once it
    merged."""

    head: str | None
    pr: int | None = None


_held = Held(None)


def land_held(name: str, ask_coderabbit: bool, fixes_main: bool) -> Landing:
    """`land`, posting `ADMITTED` failure on the head a stop (or an
    interrupt) holds, with the reason."""
    try:
        return land(name, ask_coderabbit, fixes_main)
    except BaseException as error:
        post_admitted(_held.head, "failure", held_why(error))
        raise


def land(name: str, ask_coderabbit: bool = False, fixes_main: bool = False, again: bool = False) -> Landing:
    """Land the worktree's PR (`again`: once more, after main moved outside
    the train while it was armed; #63), or skip it when it merged before the
    train reached it (`skip_merged_outside`); what it did."""
    wt = WORKTREES / name
    if not wt.is_dir():
        raise Stop(f"{name}: no worktree")
    target_env(wt)
    branch = run("git", "branch", "--show-current", cwd=wt)
    if not branch:
        raise Stop(f"{name}: no branch checked out (a detached HEAD)")
    view = pr_for(name, branch, wt)
    if isinstance(view, Landing):
        return view
    pr = view["number"]
    _held.pr, _held.head = pr, view.get("headRefOid")
    # Read before anything is pushed or armed (the merge wait reads them
    # again, from the cache): a read of main's rules that keeps failing stops
    # the train here, with nothing to undo.
    required_names()
    if PARKED in label_names(view):
        unpark(pr)
    watch()

    run("git", "fetch", "-q", "origin", cwd=wt)
    old = remote_head(wt, branch)
    if not old:
        raise Stop(f"#{pr}: {branch} isn't on origin")
    base = run("git", "rev-parse", ORIGIN_MAIN, cwd=wt)
    if subprocess.run(("git", "rebase", "-q", ORIGIN_MAIN), cwd=wt, capture_output=True, check=False).returncode:
        run("git", "rebase", "--abort", cwd=wt, check=False)
        raise Stop(f"#{pr}: rebase conflict")
    lane = changed_lanes(wt, ORIGIN_MAIN, "HEAD")
    if lane.get("docs-only") == "true" and DOCS_CHECKS:
        docs_checks(wt, pr)
    else:
        quick_ci(wt, pr)

    tested = run("git", "rev-parse", "HEAD", cwd=wt)
    if old != tested:
        try:
            push = git_call(("git", "push", "-q", f"--force-with-lease={branch}:{old}", "origin", "HEAD"), wt)
        except GitNoAnswer as unanswered:
            if BYPASS.search(unanswered.stderr):
                raise Stop(f"#{pr}: the push bypassed a rule, then gave no answer; not marking ready") from None
            # It may have reached GitHub: GitHub's head, read next, decides.
            say(f"#{pr}: {unanswered}; reading GitHub's head")
            push = UNANSWERED_PUSH
        if push.returncode or re.search(r"bypass", push.stderr, re.IGNORECASE):
            raise Stop(f"#{pr}: push failed or bypassed a rule; not marking ready: {push.stderr.strip()[-300:]}")
    if remote_head(wt, branch) != tested:
        raise Stop(f"#{pr}: GitHub's head isn't the tested head")
    _held.head = tested
    if again:
        post_admitted(tested, "pending", "landing again after a merge outside the train")
    if fixes_main:
        say(f"#{pr} fixes main: not waiting for main's CI on {base[:9]}")
    else:
        await_main_green(base, pr)
    run("gh", "pr", "ready", str(pr), check=False)
    if ask_coderabbit:
        await_coderabbit(pr, tested)
    else:
        view = read_retrying(f"#{pr}", lambda: pr_state(pr), then="; auto-merge not turned on")
        if coderabbit_verdict(view, tested) is Review.FINDINGS:
            raise Stop(f"#{pr}: CodeRabbit left findings on {tested[:9]}; auto-merge not turned on")
    know_behind("; auto-merge not turned on")
    tip = main_tip(wt)
    if tip is not None and tip != base:
        # main moved since the rebase: arming now would merge onto a main nothing tested.
        if again:
            raise Stop(f"#{pr}: main moved again, to {tip[:9]}, before the merge was armed")
        post_admitted(tested, "failure", f"held: main moved to {tip[:9]} before the merge was armed; landing it again")
        say(f"#{pr}: main moved to {tip[:9]} before the merge was armed; landing it again on the new main")
        return land(name, ask_coderabbit, fixes_main, again=True)
    # Admitted: every check the train makes before a merge passed on `tested`,
    # though main's own CI on `base` may be unfinished (`go_past`).
    post_admitted(tested, "success", "admitted for merge")
    # Recorded before the call: GitHub may arm the merge and the call still
    # fail (no answer in time, a non-zero exit, an interrupt). Turning off a
    # merge that was never armed is harmless (`disarm`).
    _armed.add(pr)
    try:
        auto = subprocess.run(
            # GitHub refuses to arm the merge once the head isn't the tested one.
            ("gh", "pr", "merge", str(pr), "--auto", "--squash", "--match-head-commit", tested),
            env=gh_env(),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
            timeout=GH_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        # Merged or armed, the wait below sees it merge (and main's tree checked).
        auto = unanswered_arm(pr)
    by_hand = auto.returncode != 0 and "stack" in (auto.stderr + auto.stdout).lower()
    if auto.returncode and not by_hand:
        raise Stop(f"`gh pr merge` failed: {(auto.stderr or auto.stdout).strip()[-300:]}")
    if by_hand:
        say(f"#{pr} ready at {tested[:9]}; GitHub counts it in a stack, so it merges by hand once its checks pass")
    else:
        say(f"#{pr} ready, auto-merge on at {tested[:9]}")
    asked = False

    deadline = time.monotonic() + MERGE_DEADLINE_S
    with ArmedListener(pr, wt, base) as events:
        while True:
            if events.moved is None and events.look() and not asked:
                break
            watch()
            view = pr_state(pr)
            if view is not None:  # None: a network or API error; ask again on the next wake
                verdict = judge_wait(view, tested, required_names())
                # A failure only CI's own required jobs show may be a dropped shard;
                # red-first or the title failing is never one.
                dropped_maybe = (
                    verdict is Wait.CHECK_FAILED
                    and all(name not in OTHER_WORKFLOW_CHECKS for name in failed_checks(view, required_names()))
                ) or (verdict is Wait.KEEP_WAITING and cancelled_required(view, required_names()))
                extra = pr_dropped(branch, tested) if dropped_maybe else None
                if extra is not None:
                    verdict = Wait.KEEP_WAITING
                    deadline += extra
                if verdict is Wait.MERGED:
                    break
                if not asked:
                    look_behind()  # a red main stops the train, which turns the merge off on its way out
                if by_hand and not asked and verdict is Wait.KEEP_WAITING and required_passed(view, required_names()):
                    know_behind("; the merge not asked for")
                    if events.look():
                        break  # main moved: asking now would merge onto it, untested
                    try:
                        merge_async(pr, tested, view.get("title") or "")
                        asked = True
                    except NoAnswer as late:
                        # GitHub may have merged anyway: the next read says so, or asks again.
                        say(f"#{pr}: {late}; reading the PR again")
                if verdict is Wait.CHECK_FAILED:
                    raise Stop(f"#{pr}: failed checks: {', '.join(failed_checks(view))}")
                if verdict is Wait.REVIEW_FINDINGS:
                    raise Stop(
                        f"#{pr}: review findings from {', '.join(review_findings(view, tested))} on the tested head"
                    )
                if verdict is not Wait.KEEP_WAITING:
                    raise Stop(f"#{pr}: {verdict.value}")
            left = deadline - time.monotonic()
            if left <= 0:
                raise Stop(f"#{pr}: not merged after {MERGE_DEADLINE_S // 3600} h")
            # No event tells that main's CI failed on a commit the train went past.
            events.wait_watching(min(left, FALLBACK_POLL_S if events.alive and not _past else POLL_S))
            if events.moved is not None and not asked:
                break
            # A merge asked: wait for it; its tree check names any outside merge.

    # main's move while the train hadn't asked for the merge: GitHub's own squash, or an outside merge.
    moved = None if asked else events.moved
    own = moved is not None and own_merge(wt, moved, base, tested)
    if moved is not None and not own and not outside_moved(pr, tested, base, moved, again, armed=not by_hand):
        return land(name, ask_coderabbit, fixes_main, again=True)
    if not own:
        _armed.discard(pr)  # GitHub said merged: nothing left armed to turn off
    _held.head = None  # pragma: no mutate (merged, nothing to hold: None and "" both post nothing)
    try:
        # main's watch can see the PR's own squash before GitHub's API says it merged.
        merged = read_retrying(f"#{pr}", lambda: merged_view(pr), then="").get("mergeCommit") or {}
    except Stop as unread:
        raise Stop(f"#{pr} {UNCHECKED}: {unread}") from None
    _armed.discard(pr)
    check_merged_tree(wt, pr, tested, merged.get("oid"), base)
    clean_up(wt, branch, pr, tested)
    return Landing.LANDED


def check_merged_tree(wt: Path, pr: int, tested: str, merge: str | None, base: str | None) -> None:
    """Stop unless `pr`'s merge commit `merge` holds the `tested` tree,
    naming a merge outside the train before it when `base`, the main the PR
    was tested on, is known."""
    if not merge:
        raise Stop(f"#{pr} merged, but GitHub names no merge commit for it; check before the next")
    try:
        run("git", "fetch", "-q", "origin", cwd=wt)
    except Stop as unread:
        raise Stop(f"#{pr} {UNCHECKED}: {unread}") from None
    same = git_call(("git", "diff", "--quiet", tested, merge), wt).returncode == 0
    if not same:
        named = outside_named(wt, merge, pr, tested, base) if base else ""
        raise Stop(f"#{pr} merged, but main's tree differs from the tested one{named}; check before the next")
    say(f"#{pr} merged; main holds the tested tree")


def merged_view(pr: int) -> dict | None:
    """The PR's state once GitHub says it merged; None before, or on a failed read."""
    view = pr_state(pr)
    return view if view is not None and view.get("state") == "MERGED" else None


def main_tip(wt: Path) -> str | None:
    """main's tip on GitHub, read with git (no API call, no rate limit);
    None when it can't be read: unknown, read again at the next look."""
    try:
        done = git_call(("git", "ls-remote", "origin", f"refs/heads/{MAIN}"), wt)
    except (Stop, OSError):
        return None
    return ref_id(done.stdout, MAIN) if done.returncode == 0 else None


def own_merge(wt: Path, tip: str, base: str, tested: str) -> bool:
    """Whether main's new `tip` is the PR's own squash: on `base`, with the
    tested tree. Read with git alone, before any API call (Review63)."""
    run("git", "fetch", "origin", cwd=wt)
    try:
        parent = run("git", "rev-parse", f"{tip}^", cwd=wt)
    except Stop:  # a commit with no parent
        return False
    if parent != base:
        return False
    return run("git", "rev-parse", f"{tip}^{{tree}}", cwd=wt) == run("git", "rev-parse", f"{tested}^{{tree}}", cwd=wt)


def outside_moved(pr: int, tested: str, base: str, tip: str, again: bool, armed: bool) -> bool:
    """main moved to `tip` outside the train while `pr` was armed on
    `tested`: turn the merge off and confirm it off (`turn_off`), hold the
    old head, and record the outside merge. Whether GitHub merged the PR
    first (the tree check then names the outside merge); otherwise the PR
    lands once more, and a second move (`again`) stops the train."""
    if armed and turn_off(pr, f"#{pr}: main moved outside the train{' again,' if again else ''} to {tip[:9]}"):
        return True
    post_admitted(tested, "failure", f"held: main moved outside the train to {tip[:9]}; landing it again")
    _armed.discard(pr)
    outside = outside_merge(tip)
    said = f"main moved outside the train{' again,' if again else ''} to {tip[:9]} ({outside_description(outside)})"
    record_outside(pr, tested, base, outside, "stopped" if again else "landing again")
    if again:
        raise Stop(f"#{pr}: {said}; auto-merge turned off: the train lands a PR again only once")
    say(f"#{pr}: {said}; auto-merge turned off, landing it again on the new main")
    return False


def outside_named(wt: Path, commit: str | None, pr: int, tested: str, base: str) -> str:
    """What a stop on main's tree after `pr` merged as `commit` adds: the
    commit main moved to outside the train before the merge, when `commit`'s
    parent isn't `base`, the main the PR was tested on (recorded too); else
    nothing."""
    parent = run("git", "rev-parse", f"{commit}^", cwd=wt) if commit else base
    if parent == base:
        return ""
    outside = outside_merge(parent)
    record_outside(pr, tested, base, outside, "merged onto it")
    return f": main moved outside the train to {parent[:9]} ({outside_description(outside)}) before the merge"


def turn_off(pr: int, moved: str) -> bool:
    """Turn the PR's auto-merge off after main moved outside the train, and
    confirm it off by reading the PR again, before anything is pushed: a
    turn-off that fails or isn't confirmed stops the train (`moved` says
    why it turned it off), never merges. Whether GitHub merged the PR first,
    so the tree check, not a new turn, comes next."""
    try:
        run("gh", "pr", "merge", str(pr), "--disable-auto")
        failure = None
    except Stop as failed:
        failure = failed
    try:
        view = read_retrying(f"#{pr}'s merge", lambda: merge_view(pr))
    except Stop:  # its message is dropped: the stop below says the turn-off isn't confirmed
        view = {}
    state = view.get("state")
    if state == "MERGED":
        return True
    if failure is None and state == "OPEN" and not view.get("autoMergeRequest"):
        return False
    why = (
        f"turning its auto-merge off failed ({failure})"
        if failure is not None
        else "its auto-merge isn't confirmed off after the turn-off"
    )
    raise Stop(f"{moved}, and {why}; nothing was pushed")


OUTSIDE_COMMIT = """
query($owner: String!, $name: String!, $oid: GitObjectID!) {
  repository(owner: $owner, name: $name) {
    object(oid: $oid) {
      ... on Commit {
        associatedPullRequests(first: 1) { nodes { number mergedBy { login } } }
        committer { user { login } }
      }
    }
  }
}"""


def outside_merge(commit: str) -> dict:
    """A commit on main the train didn't merge: its PR and who merged it
    (the PR's merger, else the commit's committer when no PR has it), each
    None when unknown. One read; a failed one leaves both unknown and never
    stops the train."""
    answer = gh_json(
        "api", "graphql", "-f", f"query={OUTSIDE_COMMIT}",
        "-F", f"owner={REPO[0]}", "-F", f"name={REPO[1]}", "-f", f"oid={commit}",
    )  # fmt: skip
    root = answer if isinstance(answer, dict) else {}
    found = ((root.get("data") or {}).get("repository") or {}).get("object") or {}
    prs = nodes(found.get("associatedPullRequests"))
    if prs:
        number, user = prs[0].get("number"), prs[0].get("mergedBy")
    else:
        number, user = None, (found.get("committer") or {}).get("user")
    return {"commit": commit, "pr": number, "by": (user or {}).get("login")}


def outside_description(outside: dict) -> str:
    """An outside merge's PR and who made it, as far as known."""
    pr, by = outside.get("pr"), outside.get("by")
    if pr is None:
        return f"no PR, pushed by {by}" if by else "its PR and author unknown"
    return f"#{pr}, merged by {by or 'someone unknown'}"


def record_outside(pr: int, tested: str, base: str, outside: dict, action: str) -> None:
    """A receipt under state/receipts/ for a merge outside the train while
    `pr` was armed on `tested` (rebased onto `base`), and what the train did."""
    now = datetime.now().astimezone()
    path = RECEIPTS / f"{now:%Y%m%d-%H%M%S}-{outside['commit'][:9]}-outside-{pr}.json"
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt = {
        "format": 1,
        "kind": "outside-merge",
        "pr": pr,
        "tested": tested,
        "base": base,
        "commit": outside["commit"],
        "outside_pr": outside["pr"],
        "merged_by": outside["by"],
        "at": now.isoformat(timespec="seconds"),
        "action": action,
    }
    path.write_text(json.dumps(receipt) + "\n")
    say(f"receipt {path}")


def merge_view(pr: int) -> dict | None:
    """The PR's state and auto-merge request; None on a failed read."""
    answer = gh_json("pr", "view", str(pr), "--json", "state,autoMergeRequest")
    return answer if isinstance(answer, dict) else None


def unanswered_arm(pr: int) -> subprocess.CompletedProcess:
    """`gh pr merge --auto` gave no answer in time, and GitHub may have done
    anything (Ladderback #2531, 2026-12-19: merged it): the PR, read again,
    says what. Merged or armed, the train goes on to wait for the merge, as
    on the call's own success (returned); neither stops it. A failed read is
    read again (`read_retrying`); one that keeps failing stops the train,
    naming the read, and the merge, maybe armed, is turned off on the way
    out (it is on `_armed`)."""
    no_answer = f"#{pr}: `gh pr merge --auto` gave no answer in {GH_TIMEOUT_S:g} s"
    try:
        view = read_retrying(f"#{pr}'s merge", lambda: merge_view(pr), then="")
    except Stop as unread:
        raise Stop(f"{no_answer}, and {unread}") from None
    if view.get("state") == "MERGED":
        say(f"{no_answer}; GitHub had already merged it")
    elif view.get("state") == "OPEN" and view.get("autoMergeRequest"):
        say(f"{no_answer}; GitHub armed its merge, so the train waits for it")
    else:
        raise Stop(f"{no_answer}, and #{pr}, read again, is neither merged nor armed")
    # `land` reads the output only after a non-zero exit, and never the args.
    return subprocess.CompletedProcess(
        (),  # pragma: no mutate (never read: () and None read the same)
        0,
        "",  # pragma: no mutate (read only after a non-zero exit)
        "",  # pragma: no mutate (read only after a non-zero exit)
    )


def disarm_left() -> None:
    """Turns off every auto-merge the train armed and hasn't seen merge: its
    way out of a merge wait other than a merge (a stop, an error, Ctrl-C,
    SIGTERM). Each PR is forgotten once its own turn-off is done, so an
    interrupt during them (a second Ctrl-C or SIGTERM) leaves the rest to
    name."""
    try:
        for pr in sorted(_armed):
            disarm(pr)
            _armed.discard(pr)
    finally:
        if _armed:
            say(
                f"WARNING: auto-merge may still be on for {', '.join(f'#{n}' for n in sorted(_armed))}: "
                "the train ended before turning it off; turn each off with "
                "`gh pr merge <number> --disable-auto`, or the next train refuses to start"
            )


def disarm(pr: int) -> None:
    """Turns off the auto-merge the train armed on `pr` and is leaving
    without a merge. A turn-off GitHub refuses is said loudly; the stop that
    brought the train here still stands, and the next train refuses to start
    while the merge is armed. A turn-off fails, too, where nothing is armed
    any more: GitHub merged or closed the PR as the train stopped, or the
    call that armed it failed first; the PR, read again, says which."""
    try:
        run("gh", "pr", "merge", str(pr), "--disable-auto")
    except Stop as failed:
        view = gh_json("pr", "view", str(pr), "--json", "autoMergeRequest")
        if isinstance(view, dict) and not view.get("autoMergeRequest"):
            return
        still = "is still on" if isinstance(view, dict) else "may still be on"
        say(
            f"WARNING: #{pr}'s auto-merge {still}: {failed}; turn it off with "
            f"`gh pr merge {pr} --disable-auto`, or the next train refuses to start"
        )
        return
    say(f"#{pr}: auto-merge turned off")


def clean_up(wt: Path, branch: str, pr: int, head: str) -> None:
    """Bundle the merged branch, check the bundle, then remove its worktree
    (target folder included) and the branch here and on GitHub (the standing
    cleanup go-ahead). GitHub's branch goes only while its tip is still the
    merged `head`, in one push with that lease: a commit pushed after the
    merge keeps it. Anything off is said and left in place; it never stops
    the train, since the PR has already landed."""
    if run("git", "status", "--short", "--untracked-files=no", cwd=wt, check=False):
        say(f"#{pr} cleanup skipped: {wt.name} has uncommitted changes")
        return
    BUNDLES.mkdir(parents=True, exist_ok=True)
    bundle = BUNDLES / f"{safe_name(branch)}.bundle"
    made = subprocess.run(
        ("git", "bundle", "create", str(bundle), branch),
        cwd=ROOT,
        capture_output=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    checked = (
        made.returncode == 0
        and subprocess.run(
            ("git", "bundle", "verify", "-q", str(bundle)),
            cwd=ROOT,
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if not checked:
        say(f"#{pr} cleanup skipped: the bundle of {branch} didn't verify")
        return
    steps = [
        ("git", "worktree", "remove", str(wt)),
        ("git", "branch", "-D", branch),
        ("git", "push", "-q", "origin", "--delete", f"--force-with-lease={branch}:{head}", branch),
    ]
    for step in steps:
        try:
            done = git_call(step, ROOT)
        except Stop as unanswered:
            say(f"#{pr} cleanup stopped: {unanswered}")
            return
        gone = "remote ref does not exist" in done.stderr  # GitHub already deleted it
        if "stale info" in done.stderr:
            say(f"#{pr} cleanup kept {branch} on GitHub: it moved past {head[:9]}")
            return
        if done.returncode and not gone:
            say(f"#{pr} cleanup stopped at `{' '.join(step[:3])}`: {done.stderr.strip()[-200:]}")
            return
    say(f"#{pr} cleaned up: bundle {bundle.name}, worktree, branch here and on GitHub")


def await_coderabbit(pr: int, tested: str) -> None:
    """Ask CodeRabbit to review the tested head unless it already has, and
    wait for its verdict: findings or no verdict in time stop the train. A
    failed first read is read again (`read_retrying`), never "not reviewed"."""
    view = read_retrying(f"#{pr}", lambda: pr_state(pr), then="; auto-merge not turned on")
    if coderabbit_verdict(view, tested) is Review.CLEAN:
        say(f"#{pr} CodeRabbit already found nothing on {tested[:9]}")
        return
    run("gh", "pr", "comment", str(pr), "--body", f"@{CODERABBIT} review")
    asked = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 5))
    say(f"#{pr} asked CodeRabbit to review {tested[:9]}")
    deadline = time.monotonic() + REVIEW_DEADLINE_S
    asks_left = RATE_LIMIT_RETRIES
    with Listener(pr) as events:
        while True:
            watch()
            view = pr_state(pr)
            if view is not None:
                if view.get("headRefOid") != tested:
                    raise Stop(f"#{pr}: head moved while CodeRabbit reviewed")
                verdict = coderabbit_verdict(view, tested)
                if verdict is Review.CLEAN:
                    return
                if verdict is Review.FINDINGS:
                    raise Stop(f"#{pr}: CodeRabbit left findings on {tested[:9]}; auto-merge not turned on")
                minutes = rate_limited_for(view, asked)
                if minutes is not None:
                    if not asks_left:
                        raise Stop(f"#{pr}: CodeRabbit is still rate limited; auto-merge not turned on")
                    asks_left -= 1
                    say(f"#{pr} CodeRabbit is rate limited for {minutes} min; asking again after it")
                    time.sleep((minutes + 2) * 60)
                    run("gh", "pr", "comment", str(pr), "--body", f"@{CODERABBIT} review")
                    asked = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 5))
                    say(f"#{pr} asked CodeRabbit again to review {tested[:9]}")
                    deadline = time.monotonic() + REVIEW_DEADLINE_S
                    continue
            left = deadline - time.monotonic()
            if left <= 0:
                raise Stop(
                    f"#{pr}: no CodeRabbit verdict on {tested[:9]} after "
                    f"{REVIEW_DEADLINE_S // 60} min; auto-merge not turned on"
                )
            events.wait(min(left, REVIEW_POLL_S))


# --- batches: test the combined tree once (CI audit, 2026-12-16) --------------
#
# GitHub's merge queue needs an organization's repository; this is its idea
# by hand. The ruleset doesn't require a PR to be up to date
# (strict_required_status_checks_policy false) and allows squash alone, so
# PRs whose own heads passed their required checks can be squashed onto
# main one after another without a rebase and a rerun each, once the tree
# they make together has passed CI. `preflight_problems` refuses a batch if
# either setting changes.

MAX_BATCH = 3
MAX_REBUILDS = 2  # a combined tree is rebuilt at most this often (main moved, run abandoned)
CI_REPORT_S = 3 * 3600  # a combined run with no verdict by then is abandoned
DISPATCH_FIND_S = 5 * 60  # time for a dispatched run to show in the runs list
OPTIONAL_WAIT_S = 45 * 60  # after a green batch lands, time for the optional jobs before the run is canceled
PR_RUNS_LISTED = 20  # a PR head's pull_request runs read for its cost; that many means there may be more
BATCH_WT = WORKTREES / "train-batch"
RECEIPTS = SCRATCH / "state" / "receipts"
BEHAVIOR = CONFIG.behavior_label
RED_FIRST = CONFIG.red_first_check
# Jobs the CI workflow starts on any workflow_dispatch run that no required
# check needs (a full mutation run, say, of many hour-long shards).
DISPATCH_ONLY = CONFIG.dispatch_only_job_prefixes
# The required checks the CI workflow reports only on a pull_request run.
PR_ONLY = CONFIG.pr_only_checks
UNGATED = "prefix landed, tree not gated as such"
UNCHECKED = "merged, but main couldn't be read to check it"


@dataclass(frozen=True)
class Member:
    """A PR in a batch, as the preconditions read it."""

    number: int
    title: str
    head: str
    branch: str


@dataclass(frozen=True)
class Built:
    """A combined tree: `base` (main's tip it was built on) and, per member in
    order, the squash commit and the tree after it."""

    base: str
    steps: tuple[tuple[str, str], ...]

    @property
    def commit(self) -> str:
        return self.steps[-1][0]

    @property
    def tree(self) -> str:
        return self.steps[-1][1]


class Conflict(Exception):
    """Squashing the member at `index` onto the ones before it conflicted."""

    def __init__(self, index: int, detail: str = "") -> None:
        super().__init__(f"member {index} conflicts: {detail}")
        self.index = index


class CIVerdict(enum.Enum):
    GREEN = "green"
    RED = "red"
    ABANDONED = "abandoned"  # no verdict in time, or GitHub never started a required job


@dataclass(frozen=True)
class CIResult:
    verdict: CIVerdict
    run_id: int = 0
    branch: str = ""
    failed: tuple[str, ...] = ()
    why: str = ""

    @property
    def green(self) -> bool:
        return self.verdict is CIVerdict.GREEN


@dataclass(frozen=True)
class RunCost:
    """The runner time a CI run's jobs used: wall-clock seconds from each
    job's start to its end, not GitHub's billed minutes. `seconds` is None
    when the jobs couldn't be read (unknown, never zero); `complete` only when
    the run had ended and every job it listed had finished, else a lower bound."""

    seconds: float | None
    complete: bool


@dataclass(frozen=True)
class Finished:
    """What `finish` leaves of a combined run: its optional jobs' summary
    (None unless waited for) and its jobs' cost (None when no run was found)."""

    optional: dict | None
    cost: RunCost | None


def parse_batch(args: list[str]) -> list[int] | None:
    """`--batch`'s PR numbers (`#` allowed), one to `MAX_BATCH`, each once; None for usage."""
    numbers = [arg.removeprefix("#") for arg in args]
    if not numbers or len(numbers) > MAX_BATCH or not all(n.isdigit() for n in numbers):
        return None
    parsed = [int(n) for n in numbers]
    return parsed if len(set(parsed)) == len(parsed) else None


def preflight_problems(rules: object) -> list[str]:
    """What in `GET /repos/{o}/{r}/rules/branches/{base}`'s answer makes a batch
    unsafe: required checks strict (a PR must be up to date, so a squash on a
    newer main is no longer what its checks passed), a merge method beside
    squash, or required check names other than the ones this file gates."""
    rules = rules if isinstance(rules, list) else []
    by_type = {rule.get("type"): rule.get("parameters") or {} for rule in rules if isinstance(rule, dict)}
    problems = []
    checks = by_type.get("required_status_checks")
    if checks is None:
        problems.append("main has no required status checks rule")
    elif checks.get("strict_required_status_checks_policy") is not False:
        problems.append("required checks are strict: a PR must be up to date, so batching is off")
    methods = (by_type.get("pull_request") or {}).get("allowed_merge_methods")
    if methods != ["squash"]:
        problems.append(f"allowed merge methods are {methods}, not squash alone")
    names = parse_required(rules)
    if names != REQUIRED_FALLBACK:
        added, gone = sorted(names - REQUIRED_FALLBACK), sorted(REQUIRED_FALLBACK - names)
        problems.append(
            f"required checks changed (new {added}, gone {gone}); update [ci] required and [ci.feeders] "
            f"in {CONFIG.source}"
        )
    return problems


def batch_refusals(pr: dict, open_list: list[dict], seen: set[str], checks: list[dict]) -> list[str]:
    """Why `pr` (BATCH_PR's answer, labels flattened) can't join a batch.
    `open_list` is every open PR, `seen` the review ids the train has said
    (WATCH_STATE), `checks` its head's checks (`buckets`)."""
    head = pr.get("headRefOid") or ""
    reasons = []
    if pr.get("state") != "OPEN":
        reasons.append(f"is {str(pr.get('state')).lower()}")
    if pr.get("isDraft"):
        reasons.append("is a draft")
    if PARKED in label_names(pr):
        reasons.append("is parked")
    first_line = ((pr.get("body") or "").splitlines() or [""])[0]
    if pr.get("baseRefName") != MAIN or STACKED_ON.search(first_line):
        reasons.append("is stacked; land it singly (merge-async)")
    above = [p["number"] for p in open_list if p.get("baseRefName") == pr.get("headRefName")]
    if above:
        reasons.append(f"has {', '.join(f'#{n}' for n in above)} stacked on it; land it singly")
    findings = review_findings(pr, head)
    if findings:
        reasons.append(f"review findings on its head from {', '.join(findings)}")
    for review in nodes(pr.get("reviews")):
        if review.get("state") != "PENDING" and review.get("id") not in seen:
            reasons.append(f"unread review by {(review.get('author') or {}).get('login', '?')}")
    buckets = {check.get("name"): check.get("bucket") for check in checks}
    for name in sorted(REQUIRED_FALLBACK):
        state = buckets.get(name)
        if state not in READY:
            told = "hasn't reported" if state == "unreported" else f"is {state or 'missing'}"
            reasons.append(f"required check {name!r} {told} on {head[:9]}")
    if BEHAVIOR in label_names(pr) and RED_FIRST and buckets.get(RED_FIRST) != "pass":
        reasons.append(f"labeled {BEHAVIOR} but the red-first check hasn't passed")
    return reasons


def admission_refusals(pr: dict, seen: set[str], checks: list[dict]) -> list[str]:
    """Why `pr` (BATCH_PR's answer, labels flattened) mayn't be admitted for
    a merge at its head: a batch's refusals (`batch_refusals`) but the stack
    rules, since a hand merge is how a stacked PR lands."""
    unstacked = {key: value for key, value in pr.items() if key != "body"} | {"baseRefName": MAIN}
    return batch_refusals(unstacked, [], seen, checks)


def merge_refusal(pr: dict | None, tested: str) -> str | None:
    """Re-read just before a PR merges: why it mustn't (closed, a draft,
    parked, its head moved off the tested one); None when it may."""
    if pr is None:
        return "couldn't be read"
    if pr.get("state") != "OPEN":
        return f"is {str(pr.get('state')).lower()}"
    if pr.get("isDraft"):
        return "became a draft"
    if PARKED in label_names(pr):
        return "was parked"
    if pr.get("headRefOid") != tested:
        return f"head moved to {(pr.get('headRefOid') or '?')[:9]} from the tested {tested[:9]}"
    return None


def plan_batch(
    order: list[int], main_conflicts: set[int], pair_conflicts: set[frozenset[int]]
) -> tuple[list[int], list[int]]:
    """The batch and the PRs left to land singly, in the given order: a PR
    joins unless it conflicts with main or with one already in. A batch of
    fewer than two is no batch."""
    batch: list[int] = []
    single: list[int] = []
    for n in order:
        if n in main_conflicts or any(frozenset((n, b)) in pair_conflicts for b in batch):
            single.append(n)
        else:
            batch.append(n)
    if len(batch) < 2:
        return [], list(order)
    return batch, single


def plan_reasons(
    order: list[int], batch: list[int], main_conflicts: set[int], pair_conflicts: set[frozenset[int]]
) -> dict[int, str]:
    """Why each PR outside `batch` (as `plan_batch` made it) lands singly."""
    why: dict[int, str] = {}
    for n in order:
        if n in batch:
            continue
        partners = sorted(m for pair in pair_conflicts if n in pair for m in pair if m != n)
        if n in main_conflicts:
            why[n] = "conflicts with main"
        elif partners:
            why[n] = "conflicts with " + ", ".join(f"#{m}" for m in partners)
        else:
            why[n] = "no batch of two or more"
    return why


def split_on_conflict(members: list[Member], index: int) -> tuple[list[Member], list[Member]]:
    """The members before the one that conflicted stay a batch if two or
    more; the rest land singly."""
    if index < 2:
        return [], list(members)
    return list(members[:index]), list(members[index:])


class Gate(enum.Enum):
    MERGE = "merge"
    MAIN_MOVED = "main moved since the build"
    HEAD_CHANGED = "a PR's head changed since the build"


def merge_gate(tested: dict[int, str], now: dict[int, str | None], base: str, main_now: str) -> Gate:
    """After a green run: merge only the tree that ran. A changed head
    (None: no longer open) aborts; a moved main means rebuild and retest."""
    if any(now.get(n) != head for n, head in tested.items()):
        return Gate.HEAD_CHANGED
    if main_now != base:
        return Gate.MAIN_MOVED
    return Gate.MERGE


class Landed(enum.Enum):
    OK = "ok"
    MAIN_MOVED = "main moved under the batch"
    TREE_DIFFERS = "main's tree differs from the tested one"


def landed_verdict(parent: str, tree: str, expected_parent: str, expected_tree: str) -> Landed:
    """One merge's squash commit against the plan: on the commit before it, holding the tree tested."""
    if parent != expected_parent:
        return Landed.MAIN_MOVED
    if tree != expected_tree:
        return Landed.TREE_DIFFERS
    return Landed.OK


def dispatch_required(required: frozenset[str]) -> tuple[frozenset[str], frozenset[str]]:
    """The required checks a workflow_dispatch run of ci.yml reports, which
    gate the combined run, and the rest (red-first and the title are other
    workflows, the mutation check pull_request-only), which each member's own
    head passed."""
    gated = frozenset(name for name in required if name not in OTHER_WORKFLOW_CHECKS and name not in PR_ONLY)
    return gated, required - gated


def failing_jobs(jobs: list[dict], required: frozenset[str]) -> tuple[str, ...]:
    """The failed jobs a required check gates on."""
    return tuple(
        j.get("name") or "?"
        for j in jobs
        if gates(j.get("name") or "", required) and (j.get("conclusion") or "").lower() in FAILED_JOB
    )


# A failing job and the changed-paths lane of the paths it checks; any other
# job checks code (`docs-only` not "true").
JOB_LANES = CONFIG.job_lanes


def job_lane(name: str) -> str:
    return next((lane for prefix, lane in JOB_LANES if name.startswith(prefix)), "code")


def touches(member_lanes: dict[str, str], lane: str) -> bool:
    if lane == "code":
        return member_lanes.get("docs-only") != "true"
    return member_lanes.get(lane) == "true"


def bisect_candidate(order: list[int], member_lanes: dict[int, dict[str, str]], failed: tuple[str, ...]) -> int:
    """The member to retest alone after a red batch: the one whose changed
    paths (scripts/changed-paths.sh's lanes) cover every failing job's lane,
    when exactly one does; otherwise the first."""
    needed = {job_lane(name) for name in failed}
    if needed:
        matching = [n for n in order if all(touches(member_lanes.get(n) or {}, lane) for lane in needed)]
        if len(matching) == 1:
            return matching[0]
    return order[0]


@dataclass(frozen=True)
class BisectVerdict:
    """`culprit`: the PR that failed (alone, or with the retested one when it
    passed alone); `suspects` when one run can't tell; `land`: the retested
    PR, green alone on main, so it may merge."""

    culprit: int | None
    suspects: tuple[int, ...]
    land: int | None


def bisect_verdict(order: list[int], candidate: int, alone_green: bool) -> BisectVerdict:
    others = tuple(n for n in order if n != candidate)
    if not alone_green:
        return BisectVerdict(candidate, (), None)
    if len(others) == 1:
        return BisectVerdict(others[0], (), candidate)
    return BisectVerdict(None, others, candidate)


def read_retrying(what: str, read, deadline_s: float = READ_DEADLINE_S, then: str = NOTHING_RED):
    """`read()` until it gives an answer (None: a failed read, a rate limit or
    a network error), saying once that it retries; a failed read is never a
    verdict. Stops after `deadline_s`, the stop's message followed by `then`
    (as written: "; …" or empty): what the stop leaves true. The default is
    the batch's, whose reads it was made for."""
    deadline = time.monotonic() + deadline_s
    said = False
    while True:
        got = read()
        if got is not None:
            return got
        if time.monotonic() > deadline:
            raise Stop(f"couldn't read {what} for {deadline_s / 60:g} min{then}")
        if not said:
            say(f"couldn't read {what}; retrying")
            said = True
        time.sleep(READ_RETRY_S)


class Receipt:
    """One JSON receipt per batch under state/receipts/, rewritten whole at
    each step (so a crash leaves the steps so far, outcome "running"). Option
    H may skip main's push run for a commit only when a receipt lists it under
    `gated` with that commit's tree; `ungated` commits (a batch's prefix, or a
    merge after which the train stopped) never count."""

    def __init__(self, path: Path, data: dict) -> None:
        self.path = path
        self.data: dict[str, Any] = {
            "format": 1,
            "started": datetime.now().astimezone().isoformat(timespec="seconds"),
            "finished": None,
            "dry_run": False,
            "prs": [],
            "batch": [],
            "single": [],
            "attempts": [],
            "bisect": None,
            "merges": [],
            "gated": [],
            "ungated": [],
            "optional": None,
            "outcome": "running",
            "stop": None,
            **data,
        }
        self.write()

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fresh = self.path.with_suffix(".tmp")
        fresh.write_text(json.dumps(self.data, indent=1) + "\n")
        fresh.replace(self.path)

    def update(self, **values: object) -> None:
        self.data.update(values)
        self.write()

    def append(self, key: str, item: dict) -> None:
        self.data[key].append(item)
        self.write()

    def plan(self, pr: int, action: str, why: str | None = None) -> None:
        """Set the batch's action for a PR in the comparison (and why, if given)."""
        for row in (self.data.get("comparison") or {}).get("prs", []):
            if row["pr"] == pr:
                row["batch"] = action
                if why is not None:
                    row["why"] = why
                self.write()
                return

    def record_cost(self, run_id: int, cost: RunCost) -> None:
        """Put a run's cost on the attempt that dispatched it."""
        for attempt in reversed(self.data["attempts"]):
            if attempt.get("run_id") == run_id:
                seconds = cost.seconds
                attempt["runner_seconds"] = seconds
                attempt["runner_seconds_per_pr"] = None if seconds is None else seconds / len(attempt["prs"])
                attempt["runner_seconds_complete"] = cost.complete
                self.write()
                return


def comparison_row(pr: int, batch_action: str, why: str | None, serial_cost: RunCost) -> dict:
    """A PR's row in the receipt's comparison: what the serial train would do
    (rebase, gate and land it alone, at the runner time of its own CI runs)
    against what the batch plans for it, and why it lands outside the batch
    (None for a batch member)."""
    return {
        "pr": pr,
        "serial": "land-singly",
        "serial_runner_seconds": serial_cost.seconds,
        "serial_runner_seconds_complete": serial_cost.complete,
        "batch": batch_action,
        "why": why,
    }


def attempt_record(
    kind: str,
    members: list[Member],
    built: Built,
    result: CIResult | None,
    not_gated,
    lanes_: dict[str, str] | None = None,
    result_name: str | None = None,
) -> dict:
    return {
        "kind": kind,
        "prs": [m.number for m in members],
        "base": built.base,
        "steps": [
            {"pr": m.number, "head": m.head, "commit": commit, "tree": tree}
            for m, (commit, tree) in zip(members, built.steps, strict=True)
        ],
        "combined_commit": built.commit,
        "combined_tree": built.tree,
        "branch": result.branch if result else None,
        "run_id": result.run_id if result else None,
        "result": result.verdict.value if result else result_name or "dry-run",
        "failed_jobs": list(result.failed) if result else [],
        "why": result.why if result else "",
        "ci_event": "workflow_dispatch" if result else ("dry-run" if result_name is None else "not-run"),
        "gated_on_dispatch": sorted(REQUIRED_FALLBACK - set(not_gated)),
        "not_gated_on_dispatch": sorted(not_gated),
        "lanes": None if lanes_ is None else dict(sorted(lanes_.items())),
        # Filled in by `record_cost` once the run has ended; unknown until then.
        "runner_seconds": None,
        "runner_seconds_per_pr": None,
        "runner_seconds_complete": False,
    }


def end_run(result: CIResult, wait_optional: bool, ops, receipt: Receipt) -> dict | None:
    """Done with a combined run: finish it and put its cost on its attempt.
    The optional jobs' summary (None unless waited for)."""
    done = ops.finish(result, wait_optional=wait_optional)
    if done.cost is not None:
        receipt.record_cost(result.run_id, done.cost)
    return done.optional


def settle(members: list[Member], ops, receipt: Receipt, kind: str) -> tuple[Built, CIResult | None]:
    """Build the members on main's tip, run the local gate, then CI on the
    combined tree, until a green run whose tree is still main plus exactly
    these heads, or a red one. A moved main or an abandoned run rebuilds, at
    most MAX_REBUILDS times; a changed head stops. A dry run stops after the
    local gate (result None). Raises Conflict from the build. The required
    names are REQUIRED_FALLBACK: the preflight refuses a batch otherwise."""
    _, not_gated = dispatch_required(REQUIRED_FALLBACK)
    for _ in range(MAX_REBUILDS + 1):
        base = ops.main_head()
        ops.await_main(base, members[0].number)
        built = ops.build(base, members)
        lanes_ = None
        try:
            lanes_ = ops.tree_lanes(built)
            ops.local_checks(built, members, lanes_)
        except Stop:
            receipt.append(
                "attempts", attempt_record(kind, members, built, None, not_gated, lanes_, "local-gate-failed")
            )
            raise
        if ops.dry_run:
            receipt.append("attempts", attempt_record(kind, members, built, None, not_gated, lanes_))
            return built, None
        result = ops.ci(built, members)
        receipt.append("attempts", attempt_record(kind, members, built, result, not_gated, lanes_))
        if result.verdict is CIVerdict.RED:
            end_run(result, False, ops, receipt)
            return built, result
        if result.verdict is CIVerdict.ABANDONED:
            end_run(result, False, ops, receipt)
            say(f"combined run {result.run_id} abandoned ({result.why}); rebuilding")
            continue
        try:
            gate = merge_gate({m.number: m.head for m in members}, ops.heads(members), base, ops.main_head())
        except Stop:
            end_run(result, False, ops, receipt)
            raise
        if gate is Gate.MERGE:
            return built, result
        end_run(result, False, ops, receipt)
        if gate is Gate.HEAD_CHANGED:
            raise Stop(f"{gate.value} (tested {', '.join(f'#{m.number}' for m in members)}); nothing merged")
        say(f"main moved from {base[:9]} while run {result.run_id} ran; rebuilding on the new main")
    raise Stop(f"no mergeable green run after {MAX_REBUILDS + 1} builds; nothing merged")


def unchecked(member: Member, commit: str, tree: str) -> dict:
    """The receipt's row for a merge GitHub confirmed whose landing on main
    couldn't be read: what landed is unknown, not wrong."""
    return {
        "pr": member.number,
        "head": member.head,
        "merge_commit": commit,
        "parent": None,
        "observed_tree": None,
        "expected_tree": tree,
        "verdict": UNCHECKED,
    }


def unanswered_merge(pr: int) -> str:
    """The merge commit of a merge that gave no answer, once GitHub shows the
    PR merged. Closed is a refusal; still open (or unreadable) after
    MERGE_ANSWER_S is unknown, and stops the train."""
    deadline = time.monotonic() + MERGE_ANSWER_S
    while True:
        view = pr_state(pr) or {}  # None: a failed read, still unknown
        commit = (view.get("mergeCommit") or {}).get("oid")
        if view.get("state") == "MERGED" and commit:
            return commit
        if view.get("state") == "CLOSED":
            raise Stop(f"#{pr}: the merge gave no answer and the PR was closed, not merged")
        if time.monotonic() >= deadline:
            raise MergeUnknown(
                f"#{pr}: the merge gave no answer and the PR isn't merged after {MERGE_ANSWER_S // 60} min; "
                f"its outcome is unknown: check #{pr} and main before starting anything else"
            )
        time.sleep(MERGE_ANSWER_POLL_S)


def merge_all(members: list[Member], built: Built, result: CIResult, ops, receipt: Receipt) -> None:
    """Merge each member in order, pinned to its tested head, re-reading it
    first; after each, main's new commit must sit on the one before and hold
    the tree tested up to it. Any refusal or mismatch stops; what merged stays
    merged, recorded as ungated, and only the batch's last commit, when every
    merge checked out, is gated."""
    expected_parent = built.base
    landed: list[tuple[int, str]] = []

    def stop(why: str) -> Stop:
        for number, commit in landed:
            receipt.append("ungated", {"pr": number, "commit": commit, "why": UNGATED})
        receipt.update(outcome="prefix-landed" if landed else "stopped")
        done = ", ".join(f"#{n}" for n, _ in landed) or "none"
        return Stop(f"{why}; merged before it: {done}; the rest is left for the next batch")

    for member, (_, tree) in zip(members, built.steps, strict=True):
        refusal = merge_refusal(ops.reread(member.number), member.head)
        if refusal:
            raise stop(f"#{member.number} {refusal}")
        ops.status(member, "success", "admitted for merge")
        tip = ops.main_head()
        if tip != expected_parent:
            raise stop(f"main moved to {tip[:9]} mid-batch, before #{member.number}")
        try:
            commit = ops.merge(member)
        except MergeUnknown as unknown:
            _unknown_merges.add(member.number)
            raise stop(str(unknown)) from None
        except Stop as refused:
            raise stop(f"#{member.number} merge refused: {refused}") from None
        try:
            parent, observed = ops.landed(commit)
        except Stop as unread:
            receipt.append("merges", unchecked(member, commit, tree))
            landed.append((member.number, commit))
            raise stop(f"#{member.number} merged as {commit}, but {UNCHECKED}: {unread}") from None
        verdict = landed_verdict(parent, observed, expected_parent, tree)
        receipt.append(
            "merges",
            {
                "pr": member.number,
                "head": member.head,
                "merge_commit": commit,
                "parent": parent,
                "observed_tree": observed,
                "expected_tree": tree,
                "verdict": verdict.value,
            },
        )
        landed.append((member.number, commit))
        if verdict is not Landed.OK:
            raise stop(f"#{member.number} merged as {commit[:9]}, but {verdict.value}")
        say(f"#{member.number} merged as {commit[:9]}; main holds the tree tested up to it")
        expected_parent = commit
    for number, commit in landed[:-1]:
        receipt.append("ungated", {"pr": number, "commit": commit, "why": UNGATED})
    receipt.append(
        "gated",
        {"commit": landed[-1][1], "tree": built.tree, "run_id": result.run_id, "run_kind": "workflow_dispatch"},
    )


def bisect(members: list[Member], red: CIResult, ops, receipt: Receipt) -> Stop:
    """After a red batch: retest one member alone on main (one run), land it
    if it passes, and say which PR failed. Returns the Stop to raise."""
    order = [m.number for m in members]
    candidate = bisect_candidate(order, {m.number: ops.member_lanes(m) for m in members}, red.failed)
    say(
        f"batch {' '.join(f'#{n}' for n in order)} red ({', '.join(red.failed) or red.why}); retesting #{candidate} alone"
    )
    member = next(m for m in members if m.number == candidate)
    try:
        built, alone = settle([member], ops, receipt, "bisect")
    except Conflict as conflict:
        raise Stop(f"#{candidate} alone conflicts with main: {conflict}") from None
    assert alone is not None  # the dry run returns before any run, never reaching a bisect
    verdict = bisect_verdict(order, candidate, alone.green)
    receipt.update(
        bisect={
            "retested": candidate,
            "run_id": alone.run_id,
            "result": alone.verdict.value,
            "failed_jobs": list(alone.failed),
            "culprit": verdict.culprit,
            "suspects": list(verdict.suspects),
        }
    )
    if verdict.land is not None:
        try:
            merge_all([member], built, alone, ops, receipt)
        finally:
            receipt.update(optional=end_run(alone, receipt.data["outcome"] == "running", ops, receipt))
    receipt.update(outcome="red")
    failed = ", ".join(red.failed) or red.why
    if verdict.culprit == candidate:
        return Stop(f"#{candidate} fails alone ({', '.join(alone.failed)}); the batch's failing jobs: {failed}")
    if verdict.culprit is not None:
        return Stop(
            f"#{verdict.culprit} fails, alone or with #{candidate}, which passed alone and merged; failing jobs: {failed}"
        )
    suspects = " ".join(f"#{n}" for n in verdict.suspects)
    return Stop(f"#{candidate} passed alone and merged; one of {suspects} (or the two together) fails: {failed}")


def land_batch(
    batch: list[Member],
    single: list[Member],
    ops,
    receipt: Receipt,
    order: list[int] | None = None,
    why: Mapping[int, str] | None = None,
) -> None:
    """Land `batch` as one tested tree, then each of `single` on its own. A
    conflict while building shrinks the batch (the rest lands singly); a red
    batch is bisected and stops the train. The receipt's comparison has a row
    per PR in `order` (the order asked for; by default the batch, then the
    singles), with `why` a PR lands outside the batch."""
    asked = order or [m.number for m in (*batch, *single)]
    position = {n: i for i, n in enumerate(asked)}
    by_number = {m.number: m for m in (*batch, *single)}
    receipt.update(
        comparison={
            "prs": [
                comparison_row(
                    n,
                    "batch" if by_number[n] in batch else "pending",
                    (why or {}).get(n),
                    ops.pr_cost(by_number[n]),
                )
                for n in asked
            ],
        }
    )
    while batch:
        try:
            built, result = settle(batch, ops, receipt, "batch")
        except Conflict as conflict:
            batch, rest = split_on_conflict(batch, conflict.index)
            single = sorted([*rest, *single], key=lambda m: position[m.number])
            receipt.update(batch=[m.number for m in batch], single=[m.number for m in single])
            for m in rest:
                receipt.plan(m.number, "pending", f"the batch didn't build: {conflict}")
            say(f"{conflict}; {len(rest)} PR(s) fall back to landing singly")
            continue
        if result is None:
            say(
                f"dry run: would push {built.commit[:9]} (tree {built.tree[:9]}) to a train/ branch, "
                f"dispatch CI on it, then merge {' '.join(f'#{m.number}' for m in batch)} in order"
            )
            break
        if not result.green:
            raise (
                bisect(batch, result, ops, receipt)
                if len(batch) > 1
                else Stop(f"#{batch[0].number} red alone: {', '.join(result.failed) or result.why}")
            )
        try:
            merge_all(batch, built, result, ops, receipt)
        finally:
            receipt.update(optional=end_run(result, receipt.data["outcome"] == "running", ops, receipt))
        receipt.update(outcome="landed")
        break
    for member in single:
        land_one(member, ops, receipt)
    if ops.dry_run:
        receipt.update(outcome="dry-run")
    elif receipt.data["outcome"] == "running":
        receipt.update(outcome="single")


def land_batch_held(
    batch: list[Member],
    single: list[Member],
    ops,
    receipt: Receipt,
    order: list[int] | None = None,
    why: Mapping[int, str] | None = None,
) -> None:
    """`land_batch` with `ADMITTED` posted on each PR's head: pending first
    (in the batch, named by its receipt, or queued after it in landing
    order), success as each merges (`merge_all`, `land_one`), and failure
    with the reason on each PR a stop leaves unmerged. A dry run posts nothing."""
    if not ops.dry_run:
        for member in batch:
            ops.status(member, "pending", f"in batch {receipt.path.stem}")
        for place, member in enumerate(single, start=2 if batch else 1):
            ops.status(member, "pending", f"queued, {ordinal(place)}")
    _unknown_merges.clear()
    try:
        land_batch(batch, single, ops, receipt, order, why)
    except BaseException as error:
        if not ops.dry_run:
            hold_unmerged((*batch, *single), ops, receipt, held_why(error))
        raise


# The PRs of this batch whose merge gave no answer: GitHub may yet merge them.
_unknown_merges: set[int] = set()


def hold_unmerged(members: tuple[Member, ...], ops, receipt: Receipt, why: str) -> None:
    """Post `ADMITTED` failure on each member that neither merged nor has a
    merge of unknown outcome; a PR the single-PR train took is held on the
    head it held (`_held`), and not at all once it merged."""
    merged = {row.get("pr") for row in receipt.data["merges"]}
    for member in members:
        if member.number in merged or member.number in _unknown_merges:
            continue
        head = _held.head if member.number == _held.pr else member.head
        if head:
            ops.status(replace(member, head=head), "failure", why)


def land_one(member: Member, ops, receipt: Receipt) -> None:
    """A PR outside the batch. If its head already contains main's tip and
    its required checks passed there, its own PR run tested exactly the tree
    a squash makes: it merges directly, pinned, and main must then hold its
    head's tree. Otherwise the single-PR train lands it (rebase, quick-ci,
    push, auto-merge), as it does when main's tip, read again just before
    the merge, moved since the check (#73)."""
    tip = ops.main_head()
    view = ops.reread(member.number)
    direct = merge_refusal(view, member.head) is None and ops.contains(member.head, tip) and ops.required_green(member)
    receipt.plan(member.number, "merge-directly" if direct else "land-singly")
    if ops.dry_run:
        say(
            f"dry run: #{member.number} would {'merge directly' if direct else 'land singly (rebase, quick-ci, auto-merge)'}"
        )
        return
    if direct:
        ops.status(member, "success", "admitted for merge")
        now = ops.main_head()
        if now != tip:
            say(f"main moved to {now[:9]} since #{member.number} was checked; it lands singly")
            receipt.plan(member.number, "land-singly", f"main moved to {now[:9]} before its direct merge")
            direct = False  # pragma: no mutate (None reads the same: only `not direct` follows)
    if not direct:
        receipt.append("merges", {"pr": member.number, "verdict": str(ops.land_single(member))})
        return
    try:
        commit = ops.merge(member)
    except MergeUnknown:
        _unknown_merges.add(member.number)
        raise
    try:
        parent, observed = ops.landed(commit)
    except Stop as unread:
        receipt.append("merges", unchecked(member, commit, ops.tree_of(member.head)))
        receipt.append("ungated", {"pr": member.number, "commit": commit, "why": UNCHECKED})
        if receipt.data["outcome"] == "running":
            receipt.update(outcome="prefix-landed")
        raise Stop(f"#{member.number} merged directly as {commit}, but {UNCHECKED}: {unread}") from None
    verdict = landed_verdict(parent, observed, tip, ops.tree_of(member.head))
    receipt.append(
        "merges",
        {
            "pr": member.number,
            "head": member.head,
            "merge_commit": commit,
            "parent": parent,
            "observed_tree": observed,
            "expected_tree": ops.tree_of(member.head),
            "verdict": verdict.value,
        },
    )
    if verdict is not Landed.OK:
        receipt.append("ungated", {"pr": member.number, "commit": commit, "why": verdict.value})
        raise Stop(f"#{member.number} merged directly as {commit[:9]}, but {verdict.value}")
    receipt.append("gated", {"commit": commit, "tree": observed, "run_id": None, "run_kind": "pull_request"})
    say(f"#{member.number} contained main's tip; merged directly as {commit[:9]}")


# --- batches: the real git and GitHub side ------------------------------------


def dispatched_runs(branch: str) -> list | None:
    """The CI runs dispatched on `branch`; None on a failed read."""
    answer = gh_json(
        "run", "list", "--workflow", CONFIG.workflow, "--branch", branch,
        "--event", "workflow_dispatch", "--json", "databaseId,status,conclusion,headSha",
    )  # fmt: skip
    return listed(answer)


def git(*args: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    """git in `cwd`, the checkout (ROOT) by default, through `git_call`; a
    failure stops unless `check` is False."""
    done = git_call(("git", *args), cwd or ROOT)
    if check is not False and done.returncode:
        raise Stop(f"`git {' '.join(args[:2])}` failed: {(done.stderr or done.stdout).strip()[-300:]}")
    return done


def have(sha: str, cwd: Path | None = None) -> None:
    """Make sure the object is here, fetching it by id if not."""
    if git("cat-file", "-e", f"{sha}^{{commit}}", cwd=cwd, check=False).returncode:
        git("fetch", "-q", "origin", sha, cwd=cwd)


def squash_tree(base: str, head: str, cwd: Path | None = None) -> str | None:
    """The tree squashing `head` onto `base` makes (GitHub's squash: a merge
    from their merge base), with no checkout; None on a conflict."""
    done = git("merge-tree", "--write-tree", base, head, cwd=cwd, check=False)
    if done.returncode == 1:
        return None
    if done.returncode:
        raise Stop(f"`git merge-tree` failed: {done.stderr.strip()[-300:]}")
    return done.stdout.split("\n", 1)[0]


def conflicts(base: str, heads: dict[int, str], cwd: Path | None = None) -> tuple[set[int], set[frozenset[int]]]:
    """The PRs that conflict with `base` and the pairs that conflict with each
    other, each squashed onto `base` (`git merge-tree`, no checkout). The repo
    has no union-merge files (.gitattributes), so every conflict counts."""
    squashed = {n: squash_tree(base, head, cwd) for n, head in heads.items()}
    with_main = {n for n, tree in squashed.items() if tree is None}
    trees = {n: tree for n, tree in squashed.items() if tree is not None}
    pairs: set[frozenset[int]] = set()
    ok = list(trees)
    for i, a in enumerate(ok):
        for b in ok[i + 1 :]:
            done = git("merge-tree", "--write-tree", f"--merge-base={base}", trees[a], trees[b], cwd=cwd, check=False)
            if done.returncode == 1:
                pairs.add(frozenset((a, b)))
            elif done.returncode:
                raise Stop(f"`git merge-tree` failed: {done.stderr.strip()[-300:]}")
    return with_main, pairs


def build_combined(wt: Path, base: str, members: list[Member]) -> Built:
    """In the train's own worktree `wt`: main's tip, then `git merge --squash`
    of each member's tested head, committed as GitHub will title its squash.
    Raises Conflict (worktree reset) at the first that doesn't apply."""
    if not wt.is_dir():
        git("worktree", "add", "-q", "--detach", str(wt), base)
    git("checkout", "-q", "--detach", "--force", base, cwd=wt)
    git("reset", "-q", "--hard", base, cwd=wt)
    git("clean", "-q", "-fdx", "-e", "target", cwd=wt)
    steps = []
    for index, member in enumerate(members):
        have(member.head, wt)
        done = git("merge", "--squash", member.head, cwd=wt, check=False)
        if done.returncode:
            git("reset", "-q", "--hard", "HEAD", cwd=wt)
            raise Conflict(index, f"#{member.number}: {(done.stdout + done.stderr).strip()[-200:]}")
        git("commit", "-q", "--allow-empty", "--no-verify", "-m", f"{member.title} (#{member.number})", cwd=wt)
        sha = git("rev-parse", "HEAD", cwd=wt).stdout.strip()
        steps.append((sha, git("rev-parse", "HEAD^{tree}", cwd=wt).stdout.strip()))
    return Built(base, tuple(steps))


BATCH_PR = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      number title state isDraft body headRefOid headRefName baseRefName
      labels(first: 30) { nodes { name } }
      reviews(last: 50) { nodes { id author { login } state body commit { oid } } }
    }
  }
}"""


def batch_pr(pr: int) -> dict | None:
    """What the preconditions and the re-read before a merge need; labels as a list. None on a failed read."""
    answer = gh_json(
        "api",
        "graphql",
        "-f",
        f"query={BATCH_PR}",
        "-F",
        f"owner={REPO[0]}",
        "-F",
        f"name={REPO[1]}",
        "-F",
        f"number={pr}",
    )
    view = (((answer if isinstance(answer, dict) else {}).get("data") or {}).get("repository") or {}).get("pullRequest")
    if not isinstance(view, dict):
        return None
    return {**view, "labels": nodes(view.get("labels"))}


def bucket(node: dict) -> str:
    """A check's state as the train names it: `pass`, `skipping` (skipped or
    neutral, which GitHub's ruleset counts as passed), `fail`, or GitHub's own
    word lowercased (`cancelled`), `pending` while it has none."""
    outcome = node.get("conclusion") or node.get("state")
    if outcome == "SUCCESS":
        return "pass"
    if outcome in {"SKIPPED", "NEUTRAL"}:
        return "skipping"
    if failed(node):
        return "fail"
    if outcome == "EXPECTED":
        return "unreported"
    return str(outcome).lower() if outcome else "pending"


def buckets(view: dict) -> list[dict]:
    """Each check GitHub requires of the PR (`isRequired`) on its head
    (PR_STATE's answer), by its newest run as the merge wait judges it:
    `{"name", "bucket"}`. A commit status or a run of a required check's name
    that GitHub doesn't require is left out: it can't let the PR merge."""
    return [
        {"name": check_name(node), "bucket": bucket(node)}
        for node in newest_contexts(view)
        if node.get("isRequired") is True
    ]


def required_states(pr: int) -> list[dict] | None:
    """`buckets` of the PR's head; None on a failed read."""
    view = pr_state(pr)
    return None if view is None else buckets(view)


def batch_checks(pr: int) -> list[dict]:
    """The PR's checks for a batch, read again until GitHub answers; a read
    that keeps failing stops the train, naming it."""
    return read_retrying(f"#{pr}'s required check states", lambda: required_states(pr))


def checks_ready(checks: list[dict], required: frozenset[str]) -> bool:
    """Whether every required check in `checks` (`buckets`) passed or was skipped."""
    found = {check.get("name"): check.get("bucket") for check in checks}
    return all(found.get(name) in READY for name in required)


def required_passed(view: dict, required: frozenset[str]) -> bool:
    """Whether every required check on the PR's head (PR_STATE's answer) passed
    or was skipped, each by its newest run."""
    return checks_ready(buckets(view), required)


def worktree_for(branch: str) -> str | None:
    """The name of the worktree under the worktrees folder with `branch` checked
    out. git lists real paths, so both sides compare resolved: a worktrees
    folder configured through a symlink still matches."""
    folder = WORKTREES.resolve()
    path = None
    for line in git("worktree", "list", "--porcelain").stdout.splitlines():
        if line.startswith("worktree "):
            path = Path(line.removeprefix("worktree "))
        elif line == f"branch refs/heads/{branch}" and path is not None and path.parent.resolve() == folder:
            return path.name
    return None


class GitHubBatch:
    """The batch's side effects: git in the train's worktree, GitHub's API,
    the dispatched CI runs. `close` cancels any run still live, deletes its
    train/ branch and removes the worktree (target folder included)."""

    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run
        self.live: dict[str, int | None] = {}  # train/ branch → its run id

    def main_head(self) -> str:
        return read_retrying("main's tip", lambda: main_tip(ROOT))

    def await_main(self, base: str, pr: int) -> None:
        if self.dry_run:
            say(f"dry run: would wait for main's CI on {base[:9]}")
            return
        await_main_green(base, pr, NOTHING_RED, proofs=False)  # pragma: no mutate (None is as false)

    def build(self, base: str, members: list[Member]) -> Built:
        have(base)
        built = build_combined(BATCH_WT, base, members)
        say(f"built {' '.join(f'#{m.number}' for m in members)} on {base[:9]}: tree {built.tree[:9]}")
        return built

    def tree_lanes(self, built: Built) -> dict[str, str]:
        """The changed-path lanes of the combined tree since its base."""
        return changed_lanes(BATCH_WT, built.base, "HEAD")

    def local_checks(self, built: Built, members: list[Member], lanes_: dict[str, str]) -> None:
        """The local gate on the combined tree: the docs gate for a docs-only
        tree, the quick gate otherwise."""
        target_env(BATCH_WT)
        label = "batch-" + "-".join(str(m.number) for m in members)
        if lanes_.get("docs-only") == "true" and DOCS_CHECKS:
            docs_checks(BATCH_WT, label)
        else:
            quick_ci(BATCH_WT, label)

    def new_branch(self) -> str:
        name = f"train/{datetime.now():%Y%m%d-%H%M}"
        branch, n = name, 1
        while remote_head(ROOT, branch):
            n += 1
            branch = f"{name}-{n}"
        return branch

    def ci(self, built: Built, members: list[Member]) -> CIResult:
        gated, _ = dispatch_required(REQUIRED_FALLBACK)
        branch = self.new_branch()
        # Live before the push: a push that gave no answer may have made the
        # branch, which `close` deletes. Its run id isn't known yet.
        self.live[branch] = None  # pragma: no mutate (None and "" are both no run id to drop and close)
        try:
            push = git(
                "push",
                "-q",
                "origin",
                f"{built.commit}:refs/heads/{branch}",
                cwd=BATCH_WT,  # pragma: no mutate (a worktree of ROOT, git's default: both hold the built commit)
                check=False,
            )
        except GitNoAnswer as unanswered:
            if BYPASS.search(unanswered.stderr):
                raise Stop(f"the push of {branch} bypassed a rule, then gave no answer") from None
            say(f"{unanswered}; reading {branch}'s head")
            if remote_head(ROOT, branch) != built.commit:
                raise Stop(f"GitHub's head of {branch} isn't the built commit") from None
            push = UNANSWERED_PUSH
        if push.returncode or re.search(r"bypass", push.stderr, re.IGNORECASE):
            raise Stop(f"push of {branch} failed or bypassed a rule: {push.stderr.strip()[-300:]}")
        run("gh", "workflow", "run", CONFIG.workflow_file, "--ref", branch)
        found = self.find_run(branch, built.commit)
        if found is None:
            return CIResult(
                CIVerdict.ABANDONED, 0, branch, why=f"no run showed for {branch} in {DISPATCH_FIND_S // 60} min"
            )
        run_id = found["databaseId"]
        self.live[branch] = run_id
        say(f"CI dispatched on {branch} ({built.commit[:9]}): run {run_id}")
        deadline = time.monotonic() + CI_REPORT_S
        while True:
            view = read_retrying(
                f"run {run_id}",
                lambda: gh_json("run", "view", str(run_id), "--json", "databaseId,status,conclusion"),
            )
            got = read_jobs(view, gated, then=NOTHING_RED) if isinstance(view, dict) else None
            if got is not None:
                jobs, verdict = got
                extra = sorted({j.get("name") or "?" for j in jobs if (j.get("name") or "").startswith(DISPATCH_ONLY)})
                if extra:
                    say_once(built.commit, f"run {run_id} also started {', '.join(extra)}; canceled with the run")
                if verdict.dropped:
                    why = f"GitHub never started {', '.join(verdict.dropped)}"
                    return CIResult(CIVerdict.ABANDONED, run_id, branch, why=why)
                if verdict.ci is MainCI.GREEN:
                    return CIResult(CIVerdict.GREEN, run_id, branch)
                if verdict.ci is MainCI.RED:
                    return CIResult(CIVerdict.RED, run_id, branch, failing_jobs(jobs, gated))
                if view.get("status") == "completed":
                    return CIResult(
                        CIVerdict.ABANDONED, run_id, branch, why="the run ended with no verdict on the required jobs"
                    )
            if time.monotonic() > deadline:
                return CIResult(CIVerdict.ABANDONED, run_id, branch, why=f"no verdict in {CI_REPORT_S // 3600} h")
            watch()
            time.sleep(POLL_S)

    def find_run(self, branch: str, commit: str) -> dict | None:
        """The newest run dispatched on `branch` at `commit`; None when GitHub,
        read after DISPATCH_FIND_S, still lists none. A failed read is read
        again (`read_retrying`), never "no run yet"."""
        deadline = time.monotonic() + DISPATCH_FIND_S
        while True:
            runs = read_retrying(f"the CI runs of {branch}", lambda: dispatched_runs(branch))
            mine = [r for r in runs if r.get("headSha") == commit]
            if mine:
                return max(mine, key=lambda r: r.get("databaseId") or 0)
            if time.monotonic() >= deadline:
                return None
            time.sleep(10)

    def finish(self, result: CIResult, wait_optional: bool) -> Finished:
        """Done with a combined run: after a batch landed, give its optional
        jobs (but the full mutation run) up to OPTIONAL_WAIT_S and log their
        failures; then cancel what still runs, read its cost and delete the branch."""
        summary_: dict | None = None
        if result.run_id and wait_optional:
            summary_ = self.optional_results(result)
        return Finished(summary_, self.drop(result.branch))

    def optional_results(self, result: CIResult) -> dict:
        deadline = time.monotonic() + OPTIONAL_WAIT_S
        gated, _ = dispatch_required(REQUIRED_FALLBACK)
        while True:
            # Read after the merges, the jobs decide nothing: a read that keeps
            # failing to the end of the wait is a summary, never a stop.
            try:
                got = read_jobs(
                    {"databaseId": result.run_id},
                    gated,
                    then="",  # pragma: no mutate (the stop is caught below, its message never read)
                    deadline_s=deadline - time.monotonic(),
                )
            except Stop:
                return {"run_id": result.run_id, "failed": [], "unfinished": ["(jobs unreadable)"]}
            jobs = got[0] if got else []
            rest = [j for j in jobs if not (j.get("name") or "").startswith(DISPATCH_ONLY)]
            unfinished = [j.get("name") or "?" for j in rest if j.get("status") != "completed"]
            if got and (not unfinished or time.monotonic() > deadline):
                failed = [
                    j.get("name") or "?"
                    for j in rest
                    if not gates(j.get("name") or "", gated) and (j.get("conclusion") or "").lower() in FAILED_JOB
                ]
                for name in failed:
                    say(f"optional job failed on the batch's run {result.run_id}: {name} (not gating)")
                record_optional_failures(OPTIONAL_FAILURES, time.strftime("%Y-%m-%d"), result.branch, tuple(failed))
                return {"run_id": result.run_id, "failed": failed, "unfinished": unfinished}
            if time.monotonic() > deadline:
                return {"run_id": result.run_id, "failed": [], "unfinished": ["(jobs unreadable)"]}
            time.sleep(POLL_S)

    def drop(self, branch: str) -> RunCost | None:
        """Cancel the branch's run, wait (up to two minutes) for it to end,
        then read what its jobs used; delete the branch. None when no run was
        found for it."""
        run_id = self.live.pop(branch, None)
        cost = None
        if run_id:
            # A run that ended meanwhile refuses the cancel; that's fine.
            run("gh", "run", "cancel", str(run_id), check=False)  # pragma: no mutate (check=None is as falsy)
            ended = False
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                view = gh_json("run", "view", str(run_id), "--json", "status")
                if isinstance(view, dict) and view.get("status") == "completed":
                    ended = True
                    break
                time.sleep(10)
            cost = run_cost(run_id, ended)
        if branch:
            try:
                done = git(
                    "push",
                    "-q",
                    "origin",
                    "--delete",
                    branch,
                    check=False,
                )
            except Stop as unanswered:
                say(f"couldn't delete {branch}: {unanswered}")
                return cost
            if done.returncode and "remote ref does not exist" not in done.stderr:
                say(f"couldn't delete {branch}: {done.stderr.strip()[-200:]}")
        return cost

    def heads(self, members: list[Member]) -> dict[int, str | None]:
        found = {}
        for m in members:
            view = read_retrying(f"#{m.number}", lambda m=m: batch_pr(m.number))
            found[m.number] = view.get("headRefOid") if view.get("state") == "OPEN" else None
        return found

    def reread(self, pr: int) -> dict:
        return read_retrying(f"#{pr}", lambda: batch_pr(pr))

    def merge(self, member: Member) -> str:
        """The REST squash merge, pinned to the tested head; the merge commit's
        id. A main not known to be sound behind a PR landed singly before it
        stops it first."""
        know_behind(NOTHING_RED)
        try:
            out = run(
                "gh", "api", "-X", "PUT", f"repos/{'/'.join(REPO)}/pulls/{member.number}/merge",
                "-f", f"sha={member.head}", "-f", "merge_method=squash",
                "-f", f"commit_title={member.title} (#{member.number})",
            )  # fmt: skip
            return json.loads(out)["sha"]
        except NoAnswer:
            return unanswered_merge(member.number)
        except (json.JSONDecodeError, KeyError):
            raise Stop(f"#{member.number}: the merge's answer had no commit id") from None

    def landed(self, commit: str) -> tuple[str, str]:
        have(commit)
        parent = git("rev-parse", f"{commit}^").stdout.strip()
        return parent, self.tree_of(commit)

    def tree_of(self, commit: str) -> str:
        have(commit)
        return git("rev-parse", f"{commit}^{{tree}}").stdout.strip()

    def contains(self, head: str, tip: str) -> bool:
        have(head)
        have(tip)
        return git("merge-base", "--is-ancestor", tip, head, check=False).returncode == 0

    def required_green(self, member: Member) -> bool:
        return checks_ready(batch_checks(member.number), REQUIRED_FALLBACK)

    def member_lanes(self, member: Member) -> dict[str, str]:
        base = git("merge-base", ORIGIN_MAIN, member.head, check=False).stdout.strip()
        try:
            return changed_lanes(BATCH_WT, base, member.head) if base else {}
        except Stop:
            return {}

    def pr_cost(self, member: Member) -> RunCost:
        """What the PR's own pull_request runs of the CI workflow on its head
        used: the runner time the serial train spends on it when its head
        needs no rebase (a rebase runs it again).
        Partial when a run is still going, a run's jobs can't be read, or more
        runs exist than listed; unknown when no run's jobs can be read."""
        listed = PR_RUNS_LISTED
        runs = gh_json(
            "run", "list", "--workflow", CONFIG.workflow, "--commit", member.head, "--event", "pull_request",
            "--limit", str(listed), "--json", "databaseId,status",
        )  # fmt: skip
        if not isinstance(runs, list):
            return RunCost(None, False)
        known: list[float] = []
        complete = len(runs) < listed
        for r in runs:
            run_id = r.get("databaseId") if isinstance(r, dict) else None
            cost = run_cost(run_id, r.get("status") == "completed") if isinstance(run_id, int) else None
            if cost is None or cost.seconds is None:
                complete = False
                continue
            known.append(cost.seconds)
            complete = complete and cost.complete
        return RunCost(sum(known), complete) if known else RunCost(None, False)

    def status(self, member: Member, state: str, description: str) -> None:
        post_admitted(member.head, state, description)

    def land_single(self, member: Member) -> Landing:
        name = worktree_for(member.branch)
        if name is None:
            raise Stop(f"#{member.number} must land singly, but no worktree under {WORKTREES} has {member.branch}")
        return land(name)

    def close(self, receipt: Receipt) -> None:
        """Drop the runs still live (an unexpected exit left them), putting
        each one's cost on its attempt, and remove the batch worktree."""
        for branch, run_id in list(self.live.items()):
            cost = self.drop(branch)
            # `drop` returns a cost exactly when the branch had a run id, so
            # `or` for `and` can't change what is recorded.
            if run_id and cost is not None:  # pragma: no mutate
                receipt.record_cost(run_id, cost)
        if BATCH_WT.is_dir():
            git("worktree", "remove", "--force", str(BATCH_WT), check=False)


def run_batch(numbers: list[int], dry_run: bool, argv: list[str]) -> None:
    """`--batch`: preflight, preconditions, the pairwise conflict check, then
    `land_batch` with a receipt, all under the train lock (`argv` names the
    command in its holder line)."""
    with train_lock(argv):
        problems = preflight_problems(read_retrying("main's rules", main_rules))
        if problems:
            raise Stop("batching refused: " + "; ".join(problems))
        open_list = read_retrying("the open PRs", open_prs)
        seen = said_reviews()
        views = {n: read_retrying(f"#{n}", lambda n=n: batch_pr(n)) for n in numbers}
        reasons = {n: batch_refusals(views[n], open_list, seen, batch_checks(n)) for n in numbers}
        refused = [f"#{n} {reason}" for n in numbers for reason in reasons[n]]
        if not dry_run:
            for n in numbers:
                if reasons[n] and views[n].get("state") == "OPEN":
                    post_admitted(views[n].get("headRefOid"), "failure", "held: " + "; ".join(reasons[n]))
        if refused:
            raise Stop("batch refused:\n  " + "\n  ".join(refused))
        watch()
        leftover = read_retrying(
            "the dispatched CI runs",
            lambda: gh_json(
                "run", "list", "--workflow", CONFIG.workflow, "--event", "workflow_dispatch",
                "--limit", "50", "--json", "headBranch,databaseId,status",
            ),
        )  # fmt: skip
        busy = [
            r for r in leftover if str(r.get("headBranch", "")).startswith("train/") and r.get("status") != "completed"
        ]
        if busy:
            raise Stop(f"a combined run is still running ({busy[0]['headBranch']}, run {busy[0]['databaseId']})")
        members = {
            n: Member(n, views[n].get("title") or "", views[n]["headRefOid"], views[n]["headRefName"]) for n in numbers
        }
        git("fetch", "-q", "origin", MAIN)
        base = git("rev-parse", ORIGIN_MAIN).stdout.strip()
        for m in members.values():
            have(m.head)
        with_main, pairs = conflicts(base, {n: m.head for n, m in members.items()})
        batch, single = plan_batch(numbers, with_main, pairs)
        for n in with_main:
            say(f"#{n} conflicts with main {base[:9]}; it lands singly")
        for pair in pairs:
            say(f"{' and '.join(f'#{n}' for n in sorted(pair))} conflict with each other")
        say(
            f"batch: {' '.join(f'#{n}' for n in batch) or 'none'}; singly: {' '.join(f'#{n}' for n in single) or 'none'}"
        )
        receipt = Receipt(
            RECEIPTS / f"{datetime.now():%Y%m%d-%H%M%S}-{'-'.join(map(str, numbers))}.json",
            {
                "dry_run": dry_run,
                "prs": [
                    {"number": m.number, "title": m.title, "head": m.head, "branch": m.branch} for m in members.values()
                ],
                "batch": batch,
                "single": single,
            },
        )
        ops = GitHubBatch(dry_run)
        try:
            land_batch_held(
                [members[n] for n in batch],
                [members[n] for n in single],
                ops,
                receipt,
                order=numbers,
                why=plan_reasons(numbers, batch, with_main, pairs),
            )
        except Stop as stop:
            receipt.update(
                stop=str(stop), outcome="stopped" if receipt.data["outcome"] == "running" else receipt.data["outcome"]
            )
            raise
        finally:
            ops.close(receipt)
            receipt.update(finished=datetime.now().astimezone().isoformat(timespec="seconds"))
        say(f"receipt {receipt.path}")


def said_reviews() -> set[str]:
    """The ids of the reviews the train has said (WATCH_STATE)."""
    try:
        return set(json.loads(WATCH_STATE.read_text()).get("seen") or [])
    except FileNotFoundError:
        return set()


ADMIT_USAGE = "usage: merge-train admit PR    admit one PR for a hand merge, after the train's checks"


def main_refusal() -> str | None:
    """Why main's CI lets no PR be admitted now: its newest push run, on
    main's tip, judged by the required checks as the train waits on it, isn't
    green. Read once, never waited for; None when it is green."""
    then = "; nothing was posted"
    runs = read_retrying(
        "main's CI runs",
        lambda: listed(
            gh_json(
                "run", "list", "--branch", MAIN, "--event", "push", "--workflow", CONFIG.workflow,
                "--limit", "1", "--json", "status,conclusion,databaseId,event,headSha",
            )
        ),
        then=then,
    )  # fmt: skip
    verdict = judge_main(runs)
    pushed = push_runs(runs)
    if verdict in {MainCI.PENDING, MainCI.RED} and pushed:
        jobs = run_jobs(pushed[0], then)
        if jobs is not None:
            verdict = jobs.ci
    if verdict in {MainCI.GREEN, MainCI.SUPERSEDED}:
        return None
    sha = str((pushed[0] if pushed else {}).get("headSha") or "?")[:9]
    return f"main's CI is red on {sha}" if verdict is MainCI.RED else f"main's CI hasn't finished on {sha}"


def admit(pr: int) -> bool:
    """A one-off admission for a hand merge: the checks a batch makes but
    the stack rules (`admission_refusals`) on the PR's head, then `ADMITTED`
    posted there (success, or failure with the reasons) and a receipt in
    state/receipts/. Whether the PR was admitted and GitHub took the status:
    the admission is the status, so one never posted admits nothing."""
    view = read_retrying(f"#{pr}", lambda: batch_pr(pr), then="; nothing was posted")
    reasons = admission_refusals(view, said_reviews(), batch_checks(pr))
    main_red = main_refusal()
    if main_red:
        reasons.append(main_red)
    # Says the reviews just read, so the next admit counts them as read (as run_batch does).
    watch()
    head = view.get("headRefOid") or None
    if view.get("state") != "OPEN":
        # Closed or merged: nothing left to admit or hold.
        posted = False
        say(f"#{pr} held: {'; '.join(reasons)}")
    elif reasons:
        posted = post_admitted(head, "failure", "held: " + "; ".join(reasons))
        say(f"#{pr} held: {'; '.join(reasons)}")
    else:
        posted = post_admitted(head, "success", "admitted for a hand merge")
        say(f"#{pr} admitted for a hand merge")
    now = datetime.now().astimezone()
    path = RECEIPTS / f"{now:%Y%m%d-%H%M%S}-admit-{pr}.json"
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt = json.dumps(
        {
            "format": 1,
            "kind": "admit",
            "pr": pr,
            "title": view.get("title"),
            "head": head,
            "at": now.isoformat(timespec="seconds"),
            "admitted": not reasons,
            "reasons": reasons,
            "status_posted": posted,
        }
    )
    path.write_text(receipt + "\n")
    say(f"receipt {path}")
    return posted and not reasons


def admit_main(argv: list[str]) -> int:
    """`merge-train admit PR`: 0 admitted, 1 held or not posted (or a stop),
    2 bad arguments, 3 another train runs or a merge is armed."""
    if len(argv) != 1 or not argv[0].isdigit():
        print(ADMIT_USAGE, file=sys.stderr)
        return 2
    try:
        with train_lock(["admit", *argv]):
            admitted = admit(int(argv[0]))
    except Busy as busy:
        refuse(busy)
        return 3
    except Stop as stop:
        say(f"STOP: {stop}")
        return 1
    return 0 if admitted else 1


def parse_args(argv: list[str]) -> tuple[list[str], bool, bool] | None:
    """The worktrees, whether to ask CodeRabbit, and whether the first PR fixes main; None for usage."""
    flags = {"--coderabbit", "--fixes-main"}
    names = [arg for arg in argv if arg not in flags]
    if not names or any(name.startswith("-") for name in names):
        return None
    return names, "--coderabbit" in argv, "--fixes-main" in argv


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--batch":
        dry_run = "--dry-run" in argv
        numbers = parse_batch([a for a in argv[1:] if a != "--dry-run"])
        if numbers is None:
            print(__doc__, file=sys.stderr)
            return 2
        try:
            run_batch(numbers, dry_run, argv)
        except Busy as busy:
            refuse(busy)
            return 3
        except Stop as stop:
            say(f"STOP: {stop}")
            return 1
        say("done")
        return 0
    parsed = parse_args(argv)
    if parsed is None:
        print(__doc__, file=sys.stderr)
        return 2
    names, ask, fixes_main = parsed
    try:
        with train_lock(argv):
            queued = [queued_head(name) for name in names]
            for position, head in enumerate(queued, start=1):
                post_admitted(head, "pending", f"queued, {ordinal(position)}")
            for index, name in enumerate(names):
                try:
                    land_held(name, ask, fixes_main and index == 0)
                except BaseException as error:
                    why = f"held: the train stopped before it: {error}" if isinstance(error, Stop) else INTERRUPTED
                    for head in queued[index + 1 :]:
                        post_admitted(head, "failure", why)
                    raise
    except Busy as busy:
        refuse(busy)
        return 3
    except Stop as stop:
        say(f"STOP: {stop}")
        return 1
    say("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
