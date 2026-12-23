"""The steps of the train's feature scenarios (*.feature beside this file),
stepped through the fake GitHub and the scripted batch (train_fakes)."""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pytest_bdd import given, parsers, then, when
from train_fakes import (
    CHECK_MAC,
    MAIN_GREEN,
    MAIN_RED,
    MAIN_WAITING,
    NOW,
    PROOF_STEPS,
    FakeGitHub,
    FakeOps,
    H,
    World,
    capacity_notes,
    git,
    green_run,
    job,
    members,
    no_runner,
    passed_checks,
    ran_jobs,
    step,
    stub_git,
    turns,
)

from merge_train import train
from merge_train.open_pr import new_pr
from merge_train.train import CIVerdict, Receipt, Stop

SHA = "a" * 40


@dataclass
class Outcome:
    """What a When step left for the Then steps."""

    stop: Stop | None = None
    refusal: str | None = None
    batch: list[int] = field(default_factory=list)
    verdicts: list[CIVerdict] = field(default_factory=list)
    conflict_at: int | None = None
    on_ci: object = None
    pushes_after: int | None = None
    ops: FakeOps | None = None
    receipt: Receipt | None = None
    local_failure: bool = False
    main_conflicts: set[int] = field(default_factory=set)
    found: dict | None = None
    required: frozenset[str] | None = None
    exit_code: int | None = None


@pytest.fixture
def gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    monkeypatch.setattr(train, "OPTIONAL_FAILURES", tmp_path / "main-optional-failures.log")
    return FakeGitHub(monkeypatch, state=tmp_path)


@pytest.fixture
def outcome() -> Outcome:
    return Outcome()


def numbers(text: str) -> list[int]:
    return [int(n) for n in re.findall(r"#(\d+)", text)]


# --- PRs -------------------------------------------------------------------------


@given(parsers.parse("the slot limit is {limit:d}"))
def _slot_limit(limit: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "SLOT_LIMIT", limit)


@given(parsers.parse("{count:d} counted PRs are open"))
def _counted(gh: FakeGitHub, count: int) -> None:
    for n in range(1, count + 1):
        gh.open_pr(n, f"feat/{n}", title=f"PR {n}")


@given(parsers.parse("PR #{number:d} is open and parked"))
def _parked(gh: FakeGitHub, number: int) -> None:
    gh.open_pr(number, f"feat/{number}", title=f"PR {number}", labels=[train.PARKED])


@given(parsers.parse("PR #{number:d} is open"))
def _open(gh: FakeGitHub, number: int) -> None:
    gh.open_pr(number, f"feat/{number}", title=f"PR {number}", draft=True)


@given(parsers.parse("PR #{number:d} is open and ready"))
def _ready(gh: FakeGitHub, number: int) -> None:
    gh.open_pr(number, f"feat/{number}", title=f"PR {number}")


@given(parsers.parse('"{who}" requested changes on PR #{number:d}'))
def _changes_requested(gh: FakeGitHub, who: str, number: int) -> None:
    review(gh, who, number, "CHANGES_REQUESTED")


@given(parsers.parse('"{who}" commented on PR #{number:d}'))
def _commented(gh: FakeGitHub, who: str, number: int) -> None:
    review(gh, who, number, "COMMENTED")


def review(gh: FakeGitHub, who: str, number: int, state: str) -> None:
    pr = gh.prs[number]
    pr.reviews.append(
        {"id": f"r{number}-{len(pr.reviews)}", "author": {"login": who}, "state": state, "body": "", "commit": {}}
    )


@given(parsers.parse('its required check "{name}" failed'))
def _required_failed(gh: FakeGitHub, name: str) -> None:
    pr = list(gh.prs.values())[-1]
    pr.checks = [{**c, "conclusion": "FAILURE"} if c["name"] == name else c for c in passed_checks(pr.number)]


@given(parsers.parse('its optional check "{name}" failed'))
def _optional_failed(gh: FakeGitHub, name: str) -> None:
    pr = list(gh.prs.values())[-1]
    pr.checks = [*(pr.checks or passed_checks(pr.number)), {"id": f"c-{name}", "name": name, "conclusion": "FAILURE"}]


@given(parsers.parse('its required check "{name}" {first} and then {then} on a newer run'))
def _rerun(gh: FakeGitHub, name: str, first: str, then: str) -> None:
    pr = list(gh.prs.values())[-1]
    conclusion = {"failed": "FAILURE", "passed": "SUCCESS"}
    # Ladderback #2467's shape: the newer run (the higher id) started first,
    # and the rollup lists it before the older one.
    newer = {"id": f"c{pr.number}-2", "databaseId": 155291032098, "name": name, "conclusion": conclusion[then]}
    older = {"id": f"c{pr.number}-1", "databaseId": 155291025755, "name": name, "conclusion": conclusion[first]}
    newer["startedAt"], older["startedAt"] = "2026-12-19T13:55:40Z", "2026-12-19T13:55:45Z"
    pr.checks = [*(c for c in passed_checks(pr.number) if c["name"] != name), newer, older]


@given(parsers.parse("GitHub's answer of PR #{number:d}'s checks holds more than one page"))
def _cut_short(gh: FakeGitHub, number: int) -> None:
    gh.prs[number].cut_short = True


@given(parsers.parse("GitHub's answer of PR #{number:d}'s checks is of another commit"))
def _other_commit(gh: FakeGitHub, number: int) -> None:
    gh.prs[number].rollup_oid = "f" * 40


@given(parsers.parse('its required check "{name}" failed and a commit status of that name passed'))
def _status_beside(gh: FakeGitHub, name: str) -> None:
    pr = list(gh.prs.values())[-1]
    status = {"id": f"s{pr.number}", "context": name, "state": "SUCCESS", "createdAt": "2026-12-19T16:39:08Z"}
    pr.checks = [{**c, "conclusion": "FAILURE"} if c["name"] == name else c for c in passed_checks(pr.number)]
    pr.checks.append(status)


@given(parsers.parse('its required check "{name}" has no run yet'))
def _no_run(gh: FakeGitHub, name: str) -> None:
    pr = list(gh.prs.values())[-1]
    pr.checks = [c for c in passed_checks(pr.number) if c["name"] != name]


@given(parsers.parse('its required check "{name}" is queued'))
def _queued(gh: FakeGitHub, name: str) -> None:
    pr = list(gh.prs.values())[-1]
    pr.checks = [{**c, "conclusion": None} if c["name"] == name else c for c in passed_checks(pr.number)]


@given(parsers.parse('its required check "{name}" ended {conclusion}'))
def _ended(gh: FakeGitHub, name: str, conclusion: str) -> None:
    pr = list(gh.prs.values())[-1]
    pr.checks = [{**c, "conclusion": conclusion} if c["name"] == name else c for c in passed_checks(pr.number)]


@given(parsers.parse('its required commit status "{name}" {first} and then {then} on a newer entry'))
def _restatus(gh: FakeGitHub, name: str, first: str, then: str) -> None:
    pr = list(gh.prs.values())[-1]
    state = {"failed": "FAILURE", "passed": "SUCCESS"}
    newer = {"id": f"s{pr.number}-2", "createdAt": "2026-12-19T13:55:40Z", "context": name, "state": state[then]}
    older = {"id": f"s{pr.number}-1", "createdAt": "2026-12-19T13:39:12Z", "context": name, "state": state[first]}
    pr.checks = [*(c for c in passed_checks(pr.number) if c["name"] != name), newer, older]


@when("a new counted PR is opened")
def _new_counted(gh: FakeGitHub, outcome: Outcome) -> None:
    outcome.refusal = train.refusal(train.open_prs() or [], new_pr("feat: new", "", "feat/new", []))


@when("a new parked PR is opened that stacks on nothing")
def _new_parked(gh: FakeGitHub, outcome: Outcome) -> None:
    outcome.refusal = train.refusal(train.open_prs() or [], new_pr("feat: new", "", "feat/new", [train.PARKED]))


@when(parsers.parse("the train takes PR #{number:d}"))
def _takes(gh: FakeGitHub, outcome: Outcome, number: int) -> None:
    try:
        train.unpark(number)
    except Stop as stop:
        outcome.stop = stop


@when("the train watches the open PRs twice")
def _watches(gh: FakeGitHub) -> None:
    train.watch()
    gh.clock.sleep(train.WATCH_EVERY_S)
    train.watch()


@when(parsers.parse("PR #{number:d} is checked for a batch"))
def _checked_for_batch(gh: FakeGitHub, outcome: Outcome, number: int) -> None:
    try:
        seen = set(train.json.loads(train.WATCH_STATE.read_text()).get("seen") or [])
    except FileNotFoundError:
        seen = set()
    try:
        checks = train.batch_checks(number)
    except Stop as stop:
        outcome.stop = stop
        return
    view = train.batch_pr(number)
    assert view is not None
    outcome.refusal = "; ".join(train.batch_refusals(view, train.open_prs() or [], seen, checks)) or None


@then(parsers.parse('it is refused with "{text}"'))
def _refused(outcome: Outcome, text: str) -> None:
    assert outcome.refusal is not None and text in outcome.refusal, outcome.refusal


@then("it fits")
def _fits(outcome: Outcome) -> None:
    assert outcome.refusal is None


@then(parsers.parse("PR #{number:d} is still parked"))
def _still_parked(gh: FakeGitHub, number: int) -> None:
    assert train.PARKED in gh.prs[number].labels


@then(parsers.parse("PR #{number:d} is no longer parked"))
def _unparked(gh: FakeGitHub, outcome: Outcome, number: int) -> None:
    assert outcome.stop is None
    assert train.PARKED not in gh.prs[number].labels


@then(parsers.parse('it says "{line}" once'))
def _says_once(gh: FakeGitHub, line: str) -> None:
    assert gh.said.count(line) == 1, gh.said


@then(parsers.parse('it says nothing about "{text}"'))
def _says_nothing(gh: FakeGitHub, text: str) -> None:
    assert not any(text in line for line in gh.said), gh.said


# --- main's CI -------------------------------------------------------------------


@given(parsers.parse("main's CI on the tested commit passes after {minutes:d} minutes"))
def _passes_after(gh: FakeGitHub, minutes: int) -> None:
    gh.main_ready_at = minutes * 60.0


@given(parsers.parse('main\'s CI on the tested commit failed in the required check "{name}"'))
def _red_main(gh: FakeGitHub, name: str) -> None:
    gh.attempts = [(green_run(job(name, conclusion="failure")), "failure")]


@given(parsers.parse('main\'s CI on the tested commit failed only in the optional job "{name}"'))
def _optional_red(gh: FakeGitHub, name: str) -> None:
    gh.attempts = [(green_run(job(name, conclusion="failure")), "failure")]


@given("main's CI canceled the macOS check once for want of a runner")
def _no_runner_once(gh: FakeGitHub) -> None:
    gh.attempts = [(green_run(no_runner(7)), "failure"), (green_run(), "success")]
    gh.annotations[7] = capacity_notes()


@given("main's CI keeps canceling the macOS check for want of a runner")
def _no_runner_always(gh: FakeGitHub) -> None:
    gh.attempts = [(green_run(no_runner(100 + n)), "failure") for n in range(train.CAPACITY_RERUNS + 1)]
    for n in range(train.CAPACITY_RERUNS + 1):
        gh.annotations[100 + n] = capacity_notes()


@given("GitHub never starts the macOS check, with no capacity notice")
def _never_started(gh: FakeGitHub) -> None:
    made = datetime.fromtimestamp(NOW - 30 * 60, UTC).isoformat()
    stuck = job(CHECK_MAC, "queued", None, id=3, runner_name=None, created_at=made)
    gh.attempts = [(green_run(stuck), "failure"), (green_run(stuck), "failure")]


@when(parsers.parse("PR #{number:d} waits for main's CI"))
def _waits(gh: FakeGitHub, outcome: Outcome, number: int) -> None:
    try:
        train.await_main_green(SHA, number)
    except Stop as stop:
        outcome.stop = stop


@then(parsers.parse("the train says once that PR #{number:d} waits for main's CI"))
def _said_waits(gh: FakeGitHub, number: int) -> None:
    assert [line for line in gh.said if line.startswith(f"#{number} waits for main's CI")] == [
        f"#{number} waits for main's CI on {SHA[:9]}"
    ]


@then(parsers.parse("the wait ends after at least {minutes:d} minutes"))
def _ends_after(gh: FakeGitHub, outcome: Outcome, minutes: int) -> None:
    assert outcome.stop is None
    assert gh.clock.monotonic() >= minutes * 60


@then("the wait ends")
def _ends(outcome: Outcome) -> None:
    assert outcome.stop is None, outcome.stop


@then(parsers.parse('the train says "{text}"'))
def _says(gh: FakeGitHub, text: str) -> None:
    assert any(text in line for line in gh.said), gh.said


@then(parsers.parse("main's run was rerun once, after at least {minutes:d} minutes"))
def _rerun_after(gh: FakeGitHub, minutes: int) -> None:
    assert len(gh.reruns) == 1
    assert gh.reruns[0] >= minutes * 60


@then(parsers.parse("main's run was rerun {count:d} times, each after a longer wait"))
def _reruns_backing_off(gh: FakeGitHub, count: int) -> None:
    assert len(gh.reruns) == count
    waited = [later - earlier for earlier, later in zip([0.0, *gh.reruns], gh.reruns, strict=False)]
    assert all(gap >= minutes * 60 for gap, minutes in zip(waited, train.CAPACITY_BACKOFF_MIN, strict=True))
    assert list(train.CAPACITY_BACKOFF_MIN) == sorted(train.CAPACITY_BACKOFF_MIN)


@then("main's run was rerun once, at once")
def _rerun_at_once(gh: FakeGitHub) -> None:
    assert gh.reruns == [0.0]


# --- batches ---------------------------------------------------------------------


@given(parsers.re(r"a batch of PRs (?P<text>.+)"))
def _batch(outcome: Outcome, text: str) -> None:
    outcome.batch = numbers(text)


@given("the local batch gate fails")
def _local_failure(outcome: Outcome) -> None:
    outcome.local_failure = True


@given("the combined run fails")
def _combined_red(outcome: Outcome) -> None:
    outcome.verdicts.append(CIVerdict.RED)


@given("the combined run passes")
def _combined_green(outcome: Outcome) -> None:
    outcome.verdicts.append(CIVerdict.GREEN)


@given("every combined run passes")
def _every_green(outcome: Outcome) -> None:
    outcome.verdicts.extend([CIVerdict.GREEN] * (train.MAX_REBUILDS + 1))


@given(parsers.parse("PR #{number:d} passes alone"))
def _alone_green(outcome: Outcome, number: int) -> None:
    outcome.verdicts.append(CIVerdict.GREEN)


@given(parsers.parse("PR #{number:d} fails alone"))
def _alone_red(outcome: Outcome, number: int) -> None:
    outcome.verdicts.append(CIVerdict.RED)


@given(parsers.parse("PR #{number:d} conflicts with the PRs before it"))
def _conflicts(outcome: Outcome, number: int) -> None:
    outcome.conflict_at = outcome.batch.index(number)


@given("main moves during the first combined run")
def _main_moves_once(outcome: Outcome) -> None:
    def move(ops: FakeOps, run: int) -> None:
        if run == 1:
            ops.main = "m2"

    outcome.on_ci = move


@given("main moves during every combined run")
def _main_keeps_moving(outcome: Outcome) -> None:
    def move(ops: FakeOps, run: int) -> None:
        ops.main = f"m{run + 1}"

    outcome.on_ci = move


@given(parsers.parse("someone pushes to main right after PR #{number:d} merges"))
def _push_after(outcome: Outcome, number: int) -> None:
    outcome.pushes_after = number


@when("the batch lands")
def _lands(outcome: Outcome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    land_scripted(outcome, tmp_path, monkeypatch, train.land_batch)


@when("the batch lands, posting the admitted status")
def _lands_posting(outcome: Outcome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    land_scripted(outcome, tmp_path, monkeypatch, train.land_batch_held)


def land_scripted(outcome: Outcome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, land) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps(outcome.verdicts, on_ci=outcome.on_ci, conflict_at=outcome.conflict_at)
    merge = ops.merge

    def merge_then_someone_pushes(member):
        commit = merge(member)
        if member.number == outcome.pushes_after:
            ops.main = "pushed-by-someone"
        return commit

    ops.merge = merge_then_someone_pushes
    outcome.ops = ops
    try:
        land(members(*outcome.batch), [], ops, Receipt(tmp_path / "receipt.json", {}))
    except Stop as stop:
        outcome.stop = stop


def landed(outcome: Outcome) -> FakeOps:
    assert outcome.ops is not None
    return outcome.ops


@then(parsers.parse("PR #{number:d} is merged"))
def _merged(outcome: Outcome, number: int) -> None:
    assert number in landed(outcome).merged


@then(parsers.re(r"PRs (?P<text>.+) are merged"))
def _all_merged(outcome: Outcome, text: str) -> None:
    assert landed(outcome).merged == numbers(text)


@then("nothing is merged")
def _nothing_merged(outcome: Outcome) -> None:
    assert landed(outcome).merged == []


@then(parsers.parse("PR #{number:d} lands on its own"))
def _single(outcome: Outcome, number: int) -> None:
    assert landed(outcome).single == [number]


@then("the batch was built twice, the second time on the new main")
def _rebuilt(outcome: Outcome) -> None:
    assert [base for base, _ in landed(outcome).builds] == ["m1", "m2"]


@given(parsers.re(r"a dry-run batch of PRs (?P<text>.+)"))
def _dry_run_batch(outcome: Outcome, text: str) -> None:
    outcome.batch = numbers(text)


@given(parsers.re(r"a dry-run of PRs (?P<text>.+), where #(?P<number>\d+) conflicts with main"))
def _dry_run_with_conflict(outcome: Outcome, text: str, number: str) -> None:
    outcome.batch = numbers(text)
    outcome.main_conflicts = {int(number)}


def comparison_rows(outcome: Outcome) -> dict[int, dict]:
    assert outcome.receipt is not None
    return {row["pr"]: row for row in outcome.receipt.data["comparison"]["prs"]}


@when("the dry-run batch runs")
def _dry_run_lands(outcome: Outcome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The plan as `run_batch` makes it: the order asked for, the PRs that
    conflict with main landing singly, and why."""
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([], dry_run=True)
    ops.tree_lanes_by_base = {"m1": {"docs-only": "false", "ui": "true"}}
    ops.pr_costs = {n: train.RunCost(60.0 * n, True) for n in outcome.batch}
    ops.fail_local = outcome.local_failure
    outcome.ops = ops
    outcome.receipt = Receipt(tmp_path / "receipt.json", {})
    order = outcome.batch
    batch, single = train.plan_batch(order, outcome.main_conflicts, set())
    why = train.plan_reasons(order, batch, outcome.main_conflicts, set())
    try:
        train.land_batch(members(*batch), members(*single), ops, outcome.receipt, order=order, why=why)
    except Stop as stop:
        outcome.stop = stop


@then(parsers.re(r"the comparison lists PRs (?P<text>.+) in the order asked for"))
def _compared_in_order(outcome: Outcome, text: str) -> None:
    assert list(comparison_rows(outcome)) == numbers(text)


@then("the serial train would land each one singly, at its own CI's runner time")
def _serial_baseline(outcome: Outcome) -> None:
    rows = comparison_rows(outcome).values()
    assert {row["serial"] for row in rows} == {"land-singly"}
    assert [(row["serial_runner_seconds"], row["serial_runner_seconds_complete"]) for row in rows] == [
        (60.0 * n, True) for n in outcome.batch
    ]


@then(parsers.re(r"(?P<text>.+) are planned as a batch"))
def _planned_batch(outcome: Outcome, text: str) -> None:
    rows = comparison_rows(outcome)
    assert [(rows[n]["batch"], rows[n]["why"]) for n in numbers(text)] == [("batch", None)] * len(numbers(text))


@then(parsers.re(r"#(?P<number>\d+) is planned to land singly because it conflicts with main"))
def _planned_single(outcome: Outcome, number: str) -> None:
    row = comparison_rows(outcome)[int(number)]
    assert (row["batch"], row["why"]) == ("land-singly", "conflicts with main")


@then("the dry-run receipt records the combined CI lanes")
def _lanes_recorded(outcome: Outcome) -> None:
    assert outcome.receipt is not None
    assert outcome.receipt.data["attempts"][0]["lanes"] == {"docs-only": "false", "ui": "true"}


@then("the local gate failure is recorded without a CI event")
def _local_failure_recorded(outcome: Outcome) -> None:
    assert outcome.receipt is not None
    assert outcome.receipt.data["attempts"][0]["kind"] == "batch"
    assert outcome.receipt.data["attempts"][0]["lanes"] == {"docs-only": "false", "ui": "true"}
    assert outcome.receipt.data["attempts"][0]["result"] == "local-gate-failed"
    assert outcome.receipt.data["attempts"][0]["ci_event"] == "not-run"


@then(parsers.parse("PR #{number:d} is left for the next batch"))
def _left(outcome: Outcome, number: int) -> None:
    assert number not in landed(outcome).merged
    assert outcome.stop is not None and "the rest is left for the next batch" in str(outcome.stop)


# --- one train at a time ---------------------------------------------------------


@dataclass
class Trains:
    """Two trains, the second started while the first does its work: what
    each did (a PR landed, a batch run) and what the second said."""

    first: list[str] = field(default_factory=list)
    first_work: list[str] = field(default_factory=list)
    first_exit: int | None = None
    second_work: list[str] = field(default_factory=list)
    second_exit: int | None = None
    second_said: list[str] = field(default_factory=list)
    second_err: str = ""
    second_gh: list[tuple[str, ...]] = field(default_factory=list)
    started: datetime | None = None
    in_second: bool = False


@pytest.fixture
def trains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Trains:
    # This test's own lock: under mutmut the configured state dir can be
    # shared by tests run in parallel.
    monkeypatch.setattr(train, "TRAIN_LOCK", tmp_path / "scratch" / "state" / "train.lock")
    return Trains()


@given(parsers.parse('a train runs "{argv}"'))
def _a_train_runs(trains: Trains, argv: str) -> None:
    trains.first = argv.split()


@when(parsers.parse('a second train starts "{second}" while the first lands its last PR'))
def _second_train(
    trains: Trains, gh: FakeGitHub, second: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first train's last piece of work starts the second train, so the
    second starts while the first is mid-train: a single train's work is
    each PR's landing; a batch's is its preflight, after which the test ends
    the batch."""

    def work(what: str, last: bool) -> None:
        if trains.in_second:
            trains.second_work.append(what)
            return
        trains.first_work.append(what)
        if not last:
            return
        trains.in_second = True
        said, calls = len(gh.said), len(gh.calls)
        capsys.readouterr()
        try:
            trains.second_exit = train.main(second.split())
        finally:
            trains.in_second = False
        trains.second_said, trains.second_gh = gh.said[said:], gh.calls[calls:]
        trains.second_err = capsys.readouterr().err

    def land(name: str, ask: bool, fixes_main: bool = False) -> None:
        work(f"land {name}", name == trains.first[-1])

    def preflight(rules: object) -> list[str]:
        work("batch", True)
        return ["the test ends the batch here"]

    monkeypatch.setattr(train, "land", land)
    monkeypatch.setattr(train, "preflight_problems", preflight)
    trains.started = datetime.now().astimezone().replace(microsecond=0)
    trains.first_exit = train.main(trains.first)


@then("the second train refuses, naming the first train's process, command and start time")
def _second_refuses(trains: Trains) -> None:
    assert trains.second_exit == 3, trains.second_err
    (said,) = trains.second_err.splitlines()
    assert said.startswith("train: STOP: another train holds state/train.lock: "), said
    assert f"merge-train run {' '.join(trains.first)} (pid {os.getpid()}, since " in said, said
    assert said.endswith("; this one touched no PR, branch or checkout"), said
    since = re.search(r"since (\S+)\)", said)
    assert since is not None and trains.started is not None
    assert trains.started <= datetime.fromisoformat(since[1]) <= datetime.now().astimezone(), said


@then("the second train touched nothing and wrote nothing to the train's log")
def _second_did_nothing(trains: Trains) -> None:
    assert trains.second_work == []
    assert trains.second_gh == []
    assert trains.second_said == []


@then(parsers.parse('the first train goes on, through "{work}"'))
def _first_goes_on(trains: Trains, work: str) -> None:
    assert trains.first_work == work.split(", ")
    assert trains.first_exit != 3


@given(parsers.parse('PR #{number:d} "{title}" into {base} has auto-merge on'))
def _armed(gh: FakeGitHub, number: int, title: str, base: str) -> None:
    gh.open_pr(number, f"feat/{number}", title=title, base=base, auto_merge=True)


@when(parsers.parse('a train runs "{argv}" alone'))
def _a_train_alone(
    trains: Trains, gh: FakeGitHub, argv: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def preflight(rules: object) -> list[str]:
        trains.first_work.append("batch")
        return ["the test ends the batch here"]

    monkeypatch.setattr(train, "land", lambda name, ask, fixes_main=False: trains.first_work.append(f"land {name}"))
    monkeypatch.setattr(train, "preflight_problems", preflight)
    capsys.readouterr()
    trains.first_exit = train.main(argv.split())
    trains.second_err = capsys.readouterr().err


@then(parsers.parse('the train goes on, through "{work}"'))
def _goes_on(trains: Trains, work: str) -> None:
    assert trains.first_work == work.split(", ")
    assert trains.first_exit != 3, trains.second_err
    assert trains.second_err == ""


@then(parsers.parse('the train refuses, naming PR #{number:d} "{title}"'))
def _refuses_armed(trains: Trains, number: int, title: str) -> None:
    assert trains.first_exit == 3, trains.second_err
    (said,) = trains.second_err.splitlines()
    assert said.startswith(f"train: STOP: auto-merge is on for #{number} ({title}): "), said
    assert said.endswith("; this one touched no PR, branch or checkout"), said


@then(parsers.parse('the train stops, saying "{text}"'))
def _train_stops_saying(trains: Trains, gh: FakeGitHub, text: str) -> None:
    assert trains.first_exit == 1, trains.second_err
    assert gh.said[-1] == f"STOP: {text}", gh.said


@then("the train did no work")
def _no_work(trains: Trains, gh: FakeGitHub) -> None:
    assert trains.first_work == []
    assert {call[1:3] for call in gh.calls} == {("pr", "list")}


@then("the train read the open PRs and touched nothing")
def _touched_nothing(trains: Trains, gh: FakeGitHub) -> None:
    assert trains.first_work == []
    assert [call[1:3] for call in gh.calls] == [("pr", "list")]
    assert all(pr.auto_merge for pr in gh.prs.values())


# --- GitHub's reads ----------------------------------------------------------------

READS = {
    "the branch's PRs": "branch",
    "main's rules": "rules",
    "the run's jobs": "jobs",
    "the jobs' annotations": "annotations",
    "the CI runs": "runs",
    "the open PRs": "open",
}


def read_calls(gh: FakeGitHub, read: str) -> list[tuple[str, ...]]:
    if READS[read] == "rules":
        rules = f"repos/{train.CONFIG.repo}/rules/branches/{train.MAIN}"
        return [call for call in gh.calls if call[1:3] == ("api", rules)]
    return [call for call in gh.calls if call[1:3] == ("pr", "list") and "--head" in call and "open" in call]


@given(parsers.parse('PR #{number:d} is open from the branch "{branch}"'))
def _open_from(gh: FakeGitHub, number: int, branch: str) -> None:
    gh.open_pr(number, branch, title=f"PR {number}")


@given(parsers.parse('PR #{number:d} is open from "{owner}"\'s fork, from the branch "{branch}"'))
def _open_from_fork(gh: FakeGitHub, number: int, owner: str, branch: str) -> None:
    gh.open_pr(number, branch, title=f"PR {number}", fork=owner)


@given(
    parsers.re(
        rf"GitHub fails (?P<times>the first|every) read of (?P<read>{'|'.join(map(re.escape, READS))})"
        r"(?: for (?P<minutes>\d+) minutes)?$"
    )
)
def _fails(gh: FakeGitHub, times: str, read: str, minutes: str | None) -> None:
    if minutes is not None:
        gh.failing_until[READS[read]] = int(minutes) * 60.0
    else:
        gh.failing[READS[read]] = 1 if times == "the first" else 10**6


@given(parsers.re(r"GitHub fails (?P<times>the first|every) read of PR #(?P<number>\d+)$"))
def _fails_pr(gh: FakeGitHub, times: str, number: str) -> None:
    gh.failing["state"] = 1 if times == "the first" else 10**6


@given(parsers.parse("PR #{number:d}'s CI never started the macOS check, with no capacity notice"))
def _pr_never_started(gh: FakeGitHub, number: int) -> None:
    """The PR's run 50 (the fake's one run) ended failed, its macOS check never started."""
    gh.open_pr(number, f"feat/{number}", title=f"PR {number}")
    _never_started(gh)
    gh.branch_runs[f"feat/{number}"] = [{"status": "completed", "conclusion": "failure", "databaseId": 50}]


@when(parsers.parse("a failed check on PR #{number:d} is checked for a job GitHub never started"))
def _checks_dropped(gh: FakeGitHub, outcome: Outcome, number: int) -> None:
    pr = gh.prs[number]
    try:
        train.pr_dropped(pr.branch, pr.head)
    except Stop as stop:
        outcome.stop = stop


@then("the PR's run was rerun once")
def _pr_rerun(gh: FakeGitHub, outcome: Outcome) -> None:
    assert outcome.stop is None, outcome.stop
    assert len(gh.reruns) == 1, gh.reruns


@then(parsers.parse('the train\'s stop reads "{text}"'))
def _stop_reads(outcome: Outcome, text: str) -> None:
    assert outcome.stop is not None and str(outcome.stop) == text, outcome.stop


@given("main's CI canceled the macOS check once, noting only GitHub's long macOS queues")
def _queue_notice_only(gh: FakeGitHub) -> None:
    gh.attempts = [(green_run(no_runner(7)), "failure"), (green_run(), "success")]
    gh.annotations[7] = [note for note in capacity_notes() if note["annotation_level"] == "notice"]


@then("main's run was never rerun")
def _never_rerun(gh: FakeGitHub) -> None:
    assert gh.reruns == []


@given(
    parsers.re(r'a combined run was dispatched on "(?P<branch>[^"]+)"(?:, showing after (?P<seconds>\d+) seconds)?$')
)
def _dispatched(gh: FakeGitHub, branch: str, seconds: str | None) -> None:
    gh.dispatch(branch)
    if seconds is not None:
        gh.dispatched[max(gh.dispatched)]["shows_at"] = float(seconds)


@when(parsers.parse('the train looks for the combined run on "{branch}"'))
def _finds_run(gh: FakeGitHub, outcome: Outcome, branch: str) -> None:
    try:
        outcome.found = train.GitHubBatch(dry_run=False).find_run(branch, H)
    except Stop as stop:
        outcome.stop = stop


@then(parsers.parse("it finds run {run_id:d}"))
def _finds_run_id(outcome: Outcome, run_id: int) -> None:
    assert outcome.stop is None, outcome.stop
    assert outcome.found is not None and outcome.found.get("databaseId") == run_id, outcome.found


@then("it finds no run")
def _finds_no_run(outcome: Outcome) -> None:
    assert outcome.stop is None, outcome.stop
    assert outcome.found is None, outcome.found


CODERABBIT_CLEAN = (
    "<!-- recent_review_status_start -->\n{none}\n<!-- recent_review_status_end -->\n"
    '<!-- change_assessment_commit:"{sha}" -->'
)
REVIEWED = "c" * 40


@given(parsers.parse("PR #{number:d} is open and ready, and CodeRabbit found nothing on its head"))
def _coderabbit_clean(gh: FakeGitHub, number: int) -> None:
    body = CODERABBIT_CLEAN.format(none=train.NO_FINDINGS, sha=REVIEWED)
    gh.open_pr(number, f"feat/{number}", title=f"PR {number}", head=REVIEWED).comments.append(
        {"author": {"login": train.CODERABBIT}, "body": body, "createdAt": "2026-12-16T13:00:00Z"}
    )


@when(parsers.parse("the train asks CodeRabbit to review PR #{number:d}'s head"))
def _asks_coderabbit(gh: FakeGitHub, outcome: Outcome, number: int) -> None:
    try:
        train.await_coderabbit(number, gh.prs[number].head)
    except Stop as stop:
        outcome.stop = stop


@then("CodeRabbit wasn't asked again")
def _not_asked(gh: FakeGitHub) -> None:
    assert not any(call[1:3] == ("pr", "comment") for call in gh.calls), gh.calls


@given(parsers.parse('main\'s rules require only "{name}"'))
def _rules_require(gh: FakeGitHub, name: str) -> None:
    gh.rules = [
        {"type": "required_status_checks", "parameters": {"required_status_checks": [{"context": name}]}},
    ]


@given("main's rules require no check")
def _rules_require_none(gh: FakeGitHub) -> None:
    gh.rules = [{"type": "pull_request", "parameters": {"allowed_merge_methods": ["squash"]}}]


@when(parsers.parse('the train looks for the open PR of "{branch}"'))
def _looks_for(gh: FakeGitHub, outcome: Outcome, branch: str) -> None:
    try:
        found = train.pr_for(branch, branch, Path(branch))
        outcome.found = found if isinstance(found, dict) else None
    except Stop as stop:
        outcome.stop = stop


@when(parsers.re(r"the train reads main's required checks(?P<twice> twice)?"))
def _reads_required(gh: FakeGitHub, outcome: Outcome, twice: str | None) -> None:
    try:
        for _ in range(2 if twice else 1):
            outcome.required = train.required_names()
    except Stop as stop:
        outcome.stop = stop


@when("GitHub answers again and the train reads main's required checks")
def _answers_again(gh: FakeGitHub, outcome: Outcome) -> None:
    gh.failing.clear()
    outcome.stop = None
    outcome.required = train.required_names()


@then(parsers.parse("it finds PR #{number:d}"))
def _finds(outcome: Outcome, number: int) -> None:
    assert outcome.stop is None, outcome.stop
    assert outcome.found is not None and outcome.found.get("number") == number, outcome.found


@then(parsers.re(r"GitHub read (?P<read>the branch's PRs|main's rules) (?P<count>once|twice)"))
def _read_count(gh: FakeGitHub, read: str, count: str) -> None:
    assert len(read_calls(gh, read)) == {"once": 1, "twice": 2}[count], gh.calls


@then(parsers.parse('the required checks are "{names}"'))
def _required_are(outcome: Outcome, names: str) -> None:
    assert outcome.stop is None, outcome.stop
    assert outcome.required == frozenset(names.split(", "))


@then("the required checks are the configured list")
def _required_fallback(outcome: Outcome) -> None:
    assert outcome.stop is None, outcome.stop
    assert outcome.required == train.REQUIRED_FALLBACK


# --- shared ----------------------------------------------------------------------


@then(parsers.parse('the train stops with "{text}"'))
def _stops(outcome: Outcome, text: str) -> None:
    assert outcome.stop is not None and text in str(outcome.stop), outcome.stop


# --- the admitted status (#14) -----------------------------------------------------


def statuses_of(outcome: Outcome, number: int) -> list[tuple[str, str]]:
    return [(state, why) for n, _, state, why in landed(outcome).statuses if n == number]


@then(parsers.re(r"PRs (?P<text>.+) were pending in the batch, then admitted in turn"))
def _pending_then_admitted(outcome: Outcome, text: str) -> None:
    prs = numbers(text)
    ops = landed(outcome)
    assert [(n, state) for n, _, state, _ in ops.statuses] == [
        *((n, "pending") for n in prs),
        *((n, "success") for n in prs),
    ]
    assert {why for _, _, state, why in ops.statuses if state == "pending"} == {"in batch receipt"}


@then(parsers.parse("PR #{number:d} is admitted"))
def _admitted(outcome: Outcome, number: int) -> None:
    assert statuses_of(outcome, number)[-1] == ("success", "admitted for merge")


@then(parsers.parse('PR #{number:d} is held with "{text}"'))
def _held(outcome: Outcome, number: int, text: str) -> None:
    state, why = statuses_of(outcome, number)[-1]
    assert state == "failure"
    assert why.startswith("held: ")
    assert text in why


@when(parsers.parse("someone admits PR #{number:d} for a hand merge"))
def _admit(gh: FakeGitHub, outcome: Outcome, number: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "TRAIN_LOCK", tmp_path / "state" / "train.lock")
    monkeypatch.setattr(train, "TRAIN_LOG", tmp_path / "state" / "train.log")
    monkeypatch.setattr(train, "RECEIPTS", tmp_path / "receipts")
    outcome.exit_code = train.admit_main([str(number)])


@then(parsers.parse("PR #{number:d}'s head is admitted for a hand merge"))
def _hand_admitted(gh: FakeGitHub, outcome: Outcome, number: int) -> None:
    assert outcome.exit_code == 0
    assert gh.status(gh.head(gh.prs[number])) == ("success", "admitted for a hand merge")


@then(parsers.parse('PR #{number:d}\'s head is held with "{text}"'))
def _hand_held(gh: FakeGitHub, outcome: Outcome, number: int, text: str) -> None:
    assert outcome.exit_code == 1
    assert gh.status(gh.head(gh.prs[number])) == ("failure", text)


@then(parsers.re(r"the (?P<what>admission|refusal) of PR #(?P<number>\d+) is recorded in a receipt"))
def _admit_receipt(gh: FakeGitHub, what: str, number: str, tmp_path: Path) -> None:
    (path,) = (tmp_path / "receipts").glob(f"*-admit-{number}.json")
    receipt = json.loads(path.read_text())
    assert (receipt["kind"], receipt["pr"]) == ("admit", int(number))
    assert receipt["head"] == gh.head(gh.prs[int(number)])
    assert receipt["admitted"] is (what == "admission")


# --- a merge outside the train while a PR is armed (#63, #73) -------------------------


@dataclass
class Armed:
    """The single-PR train's world for the outside-merge scenarios."""

    world: World
    first: str = ""
    times: int = 0
    moved: list[str] = field(default_factory=list)
    at_disarm: list[str] = field(default_factory=list)


@pytest.fixture
def armed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Armed:
    return Armed(World(tmp_path, monkeypatch))


@given(parsers.parse("PR #{number:d} is armed while its checks still run"))
def _armed_pending(armed: Armed, number: int) -> None:
    armed.first = git(armed.world.pr(number, "a", "a.txt", "A\n"), "rev-parse", "HEAD")


@given(parsers.parse("someone merges PR #{outside:d} to main by hand while PR #{number:d} is armed"))
def _outside_once(armed: Armed, outside: int, number: int) -> None:
    armed.times = 1


@given(parsers.parse("someone merges a PR to main by hand each time PR #{number:d} is armed"))
def _outside_always(armed: Armed, number: int) -> None:
    armed.times = 2


@given(parsers.parse("GitHub refuses to turn PR #{number:d}'s auto-merge off"))
def _disarm_refused(armed: Armed, number: int) -> None:
    armed.world.gh.disarm_fails.add(number)


@when(parsers.parse("the train lands PR #{number:d}"))
def _train_lands(armed: Armed, outcome: Outcome, number: int) -> None:
    gh = armed.world.gh
    armed.moved = armed.world.move_main_while_armed(armed.times)
    gh.on_disarm = lambda gh, n: armed.at_disarm.append(gh.origin_tip("feat/a"))
    try:
        train.land_held("a", False, False)
    except Stop as stop:
        outcome.stop = stop
    finally:
        train.disarm_left()


@then(parsers.parse("PR #{number:d}'s auto-merge was turned off and confirmed off before anything was pushed"))
def _disarmed_first(armed: Armed, number: int) -> None:
    calls = armed.world.gh.calls
    confirm = next(
        i for i, c in enumerate(calls) if c[1:4] == ("pr", "view", str(number)) and "state,autoMergeRequest" in c
    )
    rearm = [i for i, c in enumerate(calls) if c[1:5] == ("pr", "merge", str(number), "--auto")][1]
    assert armed.at_disarm == [armed.first]
    assert calls.index(("gh", "pr", "merge", str(number), "--disable-auto")) < confirm < rearm


@then(parsers.parse("PR #{number:d} merged on top of PR #{outside:d}'s commit, with main holding the tested tree"))
def _merged_on_top(armed: Armed, number: int, outside: int) -> None:
    world = armed.world
    assert world.gh.prs[number].state == "MERGED"
    assert git(world.origin, "rev-parse", f"{world.main()}^") == armed.moved[0]
    assert world.gh.outside[armed.moved[0]][0] == outside
    assert f"#{number} merged; main holds the tested tree" in world.gh.said


@then(parsers.parse("the outside merge of PR #{outside:d} is recorded in a receipt"))
def _outside_recorded(armed: Armed, outside: int) -> None:
    (path,) = (armed.world.base / "state" / "receipts").glob("*-outside-*.json")
    receipt = json.loads(path.read_text())
    assert (receipt["commit"], receipt["outside_pr"], receipt["merged_by"]) == (armed.moved[0], outside, "alice")


@then(parsers.parse("PR #{number:d} is neither merged nor pushed"))
def _neither(armed: Armed, number: int) -> None:
    gh = armed.world.gh
    assert gh.prs[number].state == "OPEN"
    assert gh.origin_tip(gh.prs[number].branch) == armed.first


# --- git calls to GitHub that give no answer (#72) ---------------------------------


@given(parsers.parse("PR #{number:d} is behind main"))
def _behind_main(armed: Armed, number: int) -> None:
    """The PR's branch on main's old tip, so the train rebases and pushes it."""
    armed.first = git(armed.world.pr(number, "a", "a.txt", "A\n"), "rev-parse", "HEAD")
    armed.world.gh.push_to("main", "m.txt", "M\n", "someone else's change")


@given(parsers.parse("git's push of PR #{number:d}'s branch hangs before it reaches GitHub"))
def _push_hangs_before(armed: Armed, monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    stub_git(armed.world.base / "git-stub", monkeypatch, "push*--force-with-lease*", "exec sleep 12")


@given(parsers.parse("git's push of PR #{number:d}'s branch hangs after it reaches GitHub"))
def _push_hangs_after(armed: Armed, monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    stub_git(armed.world.base / "git-stub", monkeypatch, "push*--force-with-lease*", '"$REAL" "$@"; exec sleep 12')


@given(parsers.parse("git's push of PR #{number:d}'s branch bypasses a rule, then hangs"))
def _push_bypasses_then_hangs(armed: Armed, monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    bypass = "echo 'remote: Bypassed rule violations for refs/heads/feat/a' >&2"
    stub_git(
        armed.world.base / "git-stub", monkeypatch, "push*--force-with-lease*", f'"$REAL" "$@"; {bypass}; exec sleep 12'
    )


@given(parsers.parse("git's fetches hang once PR #{number:d} has merged"))
def _fetch_hangs_after_merge(armed: Armed, monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    merged = f'"$REAL" --git-dir={shlex.quote(str(armed.world.origin))} log -1 --format=%s {train.MAIN}'
    hang = f"if {merged} | grep -qF '(#{number})'; then exec sleep 12; fi"
    stub_git(armed.world.base / "git-stub", monkeypatch, "fetch -q origin", hang)


@then(parsers.parse('the landing train said "{text}"'))
def _landing_said(armed: Armed, text: str) -> None:
    assert text in armed.world.gh.said, armed.world.gh.said


@then(parsers.parse("PR #{number:d} was never marked ready"))
def _never_ready(armed: Armed, number: int) -> None:
    assert ("gh", "pr", "ready", str(number)) not in armed.world.gh.calls


@then(parsers.parse("PR #{number:d} merged, with main holding the tested tree"))
def _merged_tested(armed: Armed, outcome: Outcome, number: int) -> None:
    assert outcome.stop is None, outcome.stop
    assert armed.world.gh.prs[number].state == "MERGED"
    assert f"#{number} merged; main holds the tested tree" in armed.world.gh.said


@then(parsers.parse("PR #{number:d} is open with its auto-merge off"))
def _open_disarmed(armed: Armed, number: int) -> None:
    pr = armed.world.gh.prs[number]
    assert (pr.state, pr.auto_merge) == ("OPEN", False)


@given(parsers.parse("PR #{number:d} contains main's tip and its required checks passed"))
def _contains_tip(outcome: Outcome, number: int) -> None:
    outcome.ops = FakeOps([])
    outcome.ops.contains_tip = True
    outcome.ops.heads_now[number] = members(number)[0].head
    outcome.batch = [number]


@given(parsers.parse("main moves just before PR #{number:d}'s direct merge"))
def _moves_before_direct(outcome: Outcome, number: int) -> None:
    ops = landed(outcome)
    tips = ["m1", "m2"]
    ops.main_head = lambda: tips.pop(0) if len(tips) > 1 else tips[0]


@when(parsers.parse("PR #{number:d} lands outside a batch"))
def _lands_outside(outcome: Outcome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    train.land_one(members(number)[0], landed(outcome), Receipt(tmp_path / "receipt.json", {}))


# --- busy checks -----------------------------------------------------------------


@dataclass
class Processes:
    """The processes the busy pattern matches, each until the fake clock's
    seconds given, under one test's folder: the train's checkout, its
    worktrees, and another repository."""

    root: Path
    elsewhere: Path
    running: list[tuple[train.BusyProcess, float]] = field(default_factory=list)
    # The train's own process and its ancestors.
    lineage: set[int] = field(default_factory=lambda: {7000})
    # The clock when the train starts waiting: not zero, so a wait's length
    # is told apart from the clock's reading.
    start: float = 3000.0


@pytest.fixture
def processes(gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Processes:
    found = Processes(tmp_path / "repo", tmp_path / "other-repo")
    gh.clock.elapsed = found.start
    (found.root / ".worktrees" / "feat-a").mkdir(parents=True)
    found.elsewhere.mkdir()
    monkeypatch.setattr(train, "BUSY", "just (test|lint|mutants)")
    monkeypatch.setattr(train, "ROOT", found.root)
    monkeypatch.setattr(train, "WORKTREES", found.root / ".worktrees")
    monkeypatch.setattr(train, "lineage", lambda: set(found.lineage))
    monkeypatch.setattr(
        train,
        "busy_processes",
        lambda: [p for p, until in found.running if gh.clock.monotonic() < until],
    )
    return found


@given(
    parsers.re(
        r'"(?P<command>[^"]+)" runs as pid (?P<pid>\d+)(?P<own>, the train\'s own \w+,)? in (?P<where>.+) '
        r"for (?P<amount>\d+) (?P<unit>minutes|seconds)"
    )
)
def _busy_runs(
    processes: Processes, command: str, pid: str, own: str | None, where: str, amount: str, unit: str
) -> None:
    if own:
        processes.lineage.add(int(pid))
    folder = {
        "another repository": processes.elsewhere,
        "a worktree of the repository": processes.root / ".worktrees" / "feat-a",
        "the repository's checkout": processes.root,
        "a folder the train can't read": None,
    }[where]
    seconds = int(amount) * (60 if unit == "minutes" else 1)
    processes.running.append((train.BusyProcess(int(pid), command, folder), processes.start + seconds))


@when("the train waits for busy checks")
def _waits_idle(processes: Processes) -> None:
    train.wait_idle()


@then(parsers.re(r"the train waited (?P<amount>\d+) (?P<unit>minutes|seconds)"))
def _waited(gh: FakeGitHub, processes: Processes, amount: str, unit: str) -> None:
    assert gh.clock.monotonic() - processes.start == int(amount) * (60 if unit == "minutes" else 1), gh.said


# --- a worktree whose PR merged outside the train (#90) --------------------------------


@dataclass
class Skips:
    """The train run over several worktrees for the merged-outside scenarios."""

    world: World
    exit_code: int | None = None
    pushed: str = ""


@pytest.fixture
def skips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Skips:
    return Skips(World(tmp_path, monkeypatch))


@given(
    parsers.re(
        r'worktree "(?P<name>\w+)"\'s PR #(?P<number>\d+) merged (?:to main|into the branch "(?P<base>\S+)") by hand$'
    )
)
def _merged_by_hand(skips: Skips, name: str, number: str, base: str | None) -> None:
    world = skips.world
    wt = world.pr(int(number), name, f"{name}.txt", f"{name.upper()}\n", draft=False)
    pr = world.gh.prs[int(number)]
    if base is not None:
        git(world.root, "push", "-q", "origin", f"origin/main:refs/heads/{base}")
        pr.base = base
    world.gh.squash(pr, git(wt, "rev-parse", "HEAD"), pr.title)


@given(parsers.parse('worktree "{name}" holds a commit made after the merge'))
def _commit_after(skips: Skips, name: str) -> None:
    wt = skips.world.root / ".worktrees" / name
    (wt / "late.txt").write_text("late\n")
    git(wt, "add", "-A")
    git(wt, "commit", "-q", "-m", "after the merge")


@given(parsers.parse('worktree "{name}"\'s PR #{number:d} closed without merging'))
def _closed(skips: Skips, name: str, number: int) -> None:
    skips.world.pr(number, name, f"{name}.txt", f"{name.upper()}\n")
    skips.world.gh.prs[number].state = "CLOSED"


@given(parsers.parse('worktree "{name}" has no PR'))
def _no_pr(skips: Skips, name: str) -> None:
    skips.world.pr(99, name, f"{name}.txt", f"{name.upper()}\n")
    del skips.world.gh.prs[99]


@given(parsers.parse('worktree "{name}"\'s PR #{number:d} is open'))
def _open_in(skips: Skips, name: str, number: int) -> None:
    skips.world.pr(number, name, f"{name}.txt", f"{name.upper()}\n")


@given(parsers.re(r"GitHub fails (?P<times>the first|every) read of the branch's last PR$"))
def _last_fails(skips: Skips, times: str) -> None:
    skips.world.gh.failing["last"] = 1 if times == "the first" else 10**6


@given(parsers.parse('the branch of worktree "{name}" had an earlier PR #{number:d}, closed without merging'))
def _earlier_closed(skips: Skips, name: str, number: int) -> None:
    """Listed first, so that only the PR's number tells which is the most recent."""
    gh = skips.world.gh
    later = dict(gh.prs)
    gh.prs.clear()
    gh.open_pr(number, f"feat/{name}", title=f"PR {number}").state = "CLOSED"
    gh.prs.update(later)


@given(parsers.parse('worktree "{name}" has an uncommitted change'))
def _uncommitted(skips: Skips, name: str) -> None:
    (skips.world.root / ".worktrees" / name / f"{name}.txt").write_text("changed here\n")


@given(parsers.parse("someone pushes a commit to feat/{name} on GitHub after the merge"))
def _pushed_after(skips: Skips, name: str) -> None:
    skips.pushed = skips.world.gh.push_to(f"feat/{name}", "after.txt", "after\n", "pushed after the merge")


@given(parsers.parse('worktree "{name}"\'s PR #{number:d} merged to main by hand after GitHub updated its branch'))
def _merged_after_update(skips: Skips, name: str, number: int) -> None:
    """GitHub's "Update branch" made the merged head: a commit the worktree never fetched."""
    world = skips.world
    world.pr(number, name, f"{name}.txt", f"{name.upper()}\n", draft=False)
    world.gh.push_to("main", "m.txt", "M\n", "someone else's change")
    pr = world.gh.prs[number]
    updated = world.gh.push_to(pr.branch, "u.txt", "U\n", "update branch")
    world.gh.squash(pr, updated, pr.title)


@given(parsers.parse("GitHub names a merged head of PR #{number:d} that no one can fetch"))
def _unfetchable_head(skips: Skips, number: int) -> None:
    skips.world.gh.prs[number].head = "f" * 40


@given(parsers.parse("GitHub gives no head for PR #{number:d}"))
def _no_head(skips: Skips, number: int) -> None:
    skips.world.gh.prs[number].head = None  # ty: ignore[invalid-assignment]


@given(
    parsers.re(
        r'worktree "(?P<name>\w+)"\'s PR #(?P<number>\d+), admitted by an earlier train, merged with '
        r"(?P<tree>its tested tree|a change nobody tested)$"
    )
)
def _admitted_merged(skips: Skips, name: str, number: str, tree: str) -> None:
    """An earlier train admitted and armed the PR, then died; GitHub merged it."""
    world = skips.world
    wt = world.pr(int(number), name, f"{name}.txt", f"{name.upper()}\n", draft=False)
    head = git(wt, "rev-parse", "HEAD")
    world.gh.statuses[head] = [("pending", "queued, 1st"), ("success", "admitted for merge")]
    pr = world.gh.prs[int(number)]
    if tree == "a change nobody tested":
        world.gh.tamper.add(pr.number)
    world.gh.squash(pr, head, pr.title)


@given(parsers.re(r"GitHub fails (?P<times>the first|every) read of the merged head's statuses$"))
def _statuses_fail(skips: Skips, times: str) -> None:
    skips.world.gh.failing["statuses"] = 1 if times == "the first" else 10**6


@given(parsers.parse('worktree "{name}" is on a detached HEAD'))
def _detached(skips: Skips, name: str) -> None:
    git(skips.world.root / ".worktrees" / name, "checkout", "-q", "--detach")


@when(parsers.parse('a train runs "{argv}" to the end'))
def _runs_to_end(skips: Skips, argv: str) -> None:
    try:
        skips.exit_code = train.main(argv.split())
    finally:
        train.disarm_left()


@then(parsers.parse('the train said "{text}"'))
def _train_said(skips: Skips, text: str) -> None:
    assert text in skips.world.gh.said, skips.world.gh.said


@then(parsers.parse('the train stopped with "{text}"'))
def _train_stopped(skips: Skips, text: str) -> None:
    assert skips.exit_code == 1
    assert skips.world.gh.said[-1] == f"STOP: {text}", skips.world.gh.said


@then(parsers.re(r'worktree "(?P<name>\w+)" and its branch are (?P<fate>gone|kept)$'))
def _worktree_fate(skips: Skips, name: str, fate: str) -> None:
    root = skips.world.root
    there = (root / ".worktrees" / name).is_dir(), bool(git(root, "branch", "--list", f"feat/{name}"))
    assert there == ((False, False) if fate == "gone" else (True, True))


@then(parsers.parse("PR #{number:d} merged, and the train finished"))
def _merged_finished(skips: Skips, number: int) -> None:
    assert skips.exit_code == 0, skips.world.gh.said
    assert skips.world.gh.prs[number].state == "MERGED"
    assert f"#{number} merged; main holds the tested tree" in skips.world.gh.said
    assert any(line.startswith(f"#{number} cleaned up: bundle ") for line in skips.world.gh.said), skips.world.gh.said


@then(parsers.parse("PR #{number:d} is still open"))
def _still_open(skips: Skips, number: int) -> None:
    assert skips.world.gh.prs[number].state == "OPEN"


@then(parsers.parse('the train never said "{text}"'))
def _never_said(skips: Skips, text: str) -> None:
    assert text not in skips.world.gh.said, skips.world.gh.said


@then(parsers.parse("the train kept feat/{name} on GitHub, with the commit pushed after the merge"))
def _kept_pushed(skips: Skips, name: str) -> None:
    gh = skips.world.gh
    assert gh.origin_tip(f"feat/{name}") == skips.pushed
    merged = gh.prs[7].head
    assert f"#7 cleanup kept feat/{name} on GitHub: it moved past {merged[:9]}" in gh.said, gh.said


@then(parsers.parse("feat/{name} is gone from GitHub"))
def _gone_from_github(skips: Skips, name: str) -> None:
    assert not git(skips.world.origin, "branch", "--list", f"feat/{name}")


@given(parsers.parse("GitHub names no merge commit for PR #{number:d}"))
def _no_merge_commit(skips: Skips, number: int) -> None:
    skips.world.gh.prs[number].merge_commit = None


@then(parsers.parse("feat/{name} is still on GitHub"))
def _still_on_github(skips: Skips, name: str) -> None:
    assert git(skips.world.origin, "branch", "--list", f"feat/{name}")


@then(parsers.parse('GitHub was never asked for the PRs of a branch but "{branch}"'))
def _never_asked_branch(skips: Skips, branch: str) -> None:
    heads = {call[call.index("--head") + 1] for call in skips.world.gh.calls if "--head" in call}
    assert heads == {branch}, heads


# --- a check on main the merged PR's own CI proves (#93) --------------------------------


@dataclass
class Proven:
    """The single-PR train over worktrees whose merged PRs may prove main's checks."""

    world: World
    exit_code: int | None = None
    landed_at: dict[int, float] = field(default_factory=dict)  # PR → the clock when it merged

    def commit(self, number: int) -> str:
        return (self.world.gh.prs[number].merge_commit or "?")[:9]


@pytest.fixture
def proven(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Proven:
    monkeypatch.setattr(train, "PROOF_STEPS", PROOF_STEPS)
    return Proven(World(tmp_path, monkeypatch))


@given(parsers.re(r"worktrees (?P<names>.+) hold PRs (?P<prs>.+)$"))
def _hold(proven: Proven, names: str, prs: str) -> None:
    for name, number in zip(re.findall(r'"(\w+)"', names), numbers(prs), strict=True):
        proven.world.pr(number, name, f"{name}.txt", f"{name.upper()}\n")


@given(parsers.parse("main's macOS check gets no runner on the commit PR #{number:d} merges as"))
def _no_runner_on(proven: Proven, number: int) -> None:
    proven.world.gh.main_after[number] = lambda now: MAIN_WAITING


@given(parsers.parse("PR #{number:d}'s own macOS check passed with a step skipped"))
def _step_skipped(proven: Proven, number: int) -> None:
    ran = [step("just test"), step("Run the service contract", "skipped")]
    proven.world.gh.prs[number].ci_jobs = ran_jobs(job(CHECK_MAC, steps=ran))


@given(parsers.parse("PR #{number:d}'s own checks finished 25 hours before it merged"))
def _old_run(proven: Proven, number: int) -> None:
    proven.world.gh.prs[number].merged_at = "2026-12-18T11:01:00Z"


@given(parsers.parse("PR #{number:d} was retargeted to main after its CI run"))
def _retargeted_after(proven: Proven, number: int) -> None:
    proven.world.gh.prs[number].retargeted = ["2026-12-16T14:30:00Z"]


@given(
    parsers.re(
        r"main's macOS check (?P<how>passes|fails) on PR #(?P<number>\d+)'s commit after (?P<minutes>\d+) minutes$"
    )
)
def _main_turns(proven: Proven, how: str, number: str, minutes: str) -> None:
    then = MAIN_GREEN if how == "passes" else MAIN_RED
    proven.world.gh.main_after[int(number)] = turns(int(minutes) * 60, then)


@given(parsers.parse("main's run on PR #{number:d}'s commit is canceled after {minutes:d} minutes"))
def _main_canceled(proven: Proven, number: int, minutes: int) -> None:
    proven.world.gh.main_after[number] = turns(minutes * 60, ("completed", "cancelled", []))


@given(parsers.parse("main's macOS check fails on PR #{number:d}'s commit once PR #{later:d} merges"))
def _main_red_once(proven: Proven, number: int, later: int) -> None:
    gh = proven.world.gh
    gh.main_after[number] = lambda now: MAIN_RED if gh.prs[later].state == "MERGED" else MAIN_WAITING


@given(parsers.parse("PR #{number:d}'s own checks take an hour"))
def _slow_checks(proven: Proven, number: int) -> None:
    pr = proven.world.gh.prs[number]
    pr.checks = [{**c, "conclusion": None} for c in passed_checks(number)]

    def pass_after_an_hour(gh: FakeGitHub, _: int) -> None:
        if gh.clock.monotonic() >= 3600:
            pr.checks = None

    proven.world.gh.on_read = pass_after_an_hour


@when(parsers.re(r'the train lands (?P<names>"a".*)$'))
def _train_lands(proven: Proven, names: str, monkeypatch: pytest.MonkeyPatch) -> None:
    gh = proven.world.gh
    squash = gh.squash

    def timed(pr, sha: str, title: str) -> str:
        proven.landed_at[pr.number] = gh.clock.monotonic()
        return squash(pr, sha, title)

    monkeypatch.setattr(gh, "squash", timed)
    proven.exit_code = train.main(re.findall(r'"(\w+)"', names))


@then(parsers.re(r"PRs (?P<text>.+) landed with no wait$"))
def _landed_at_once(proven: Proven, text: str) -> None:
    assert {n: proven.landed_at.get(n) for n in numbers(text)} == dict.fromkeys(numbers(text), 0.0)


@then(parsers.parse("PR #{number:d} landed after at least {minutes:d} minutes"))
def _landed_after(proven: Proven, number: int, minutes: int) -> None:
    assert proven.exit_code == 0, proven.world.gh.said
    assert proven.landed_at[number] >= minutes * 60


@then(parsers.parse("the train's log names the check, PR #{number:d}'s run and the commit"))
def _log_names(proven: Proven, number: int) -> None:
    assert (
        f"#8 doesn't wait for {CHECK_MAC} on main's {proven.commit(number)}: "
        f"run {900 + number} of #{number} passed it on the same files"
    ) in proven.world.gh.said


@then(parsers.parse("a receipt records the check and PR #{number:d}'s run"))
def _receipt_records(proven: Proven, number: int) -> None:
    [path] = train.RECEIPTS.glob("*-proven-*.json")
    [row] = json.loads(path.read_text())["checks"]
    assert (row["check"], row["pr"], row["run"]) == (CHECK_MAC, number, 900 + number)


@then(parsers.parse("PR #{number:d} is held because main's CI didn't pass on PR #{red:d}'s commit"))
def _held_by_red(proven: Proven, number: int, red: int) -> None:
    gh = proven.world.gh
    assert (proven.exit_code, gh.prs[number].state) == (1, "OPEN")
    unpassed = f"main's CI didn't pass on {proven.commit(red)}"
    assert any(line.startswith(f"STOP: {unpassed}") for line in gh.said), gh.said
    state, why = gh.status(gh.head(gh.prs[number])) or ("", "")
    assert state == "failure" and why.startswith(f"held: {unpassed}"), (state, why)


@then(parsers.parse("PR #{number:d}'s auto-merge is off"))
def _merge_off(proven: Proven, number: int) -> None:
    assert not proven.world.gh.prs[number].auto_merge
    assert f"#{number}: auto-merge turned off" in proven.world.gh.said
