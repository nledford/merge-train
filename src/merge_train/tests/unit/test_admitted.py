"""The `merge-train/admitted` commit status (#14), in shadow mode: posted on a
PR's exact head as the train queues, batches, holds and admits it, and by
`merge-train admit` for a hand merge; advisory, so a failed post never stops
a train."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pytest
from train_fakes import FakeGitHub, FakeOps
from train_fakes import members as _members
from train_fakes import pr_view as _pr

from merge_train import train
from merge_train.train import CIVerdict, Receipt, Stop, land_batch_held

G, R = CIVerdict.GREEN, CIVerdict.RED
ADMITTED = ("success", "admitted for merge")


@pytest.mark.parametrize(
    ("n", "said"),
    [
        (1, "1st"),
        (2, "2nd"),
        (3, "3rd"),
        (4, "4th"),
        (10, "10th"),
        (11, "11th"),
        (12, "12th"),
        (13, "13th"),
        (21, "21st"),
        (22, "22nd"),
        (23, "23rd"),
        (101, "101st"),
        (111, "111th"),
        (112, "112th"),
        (113, "113th"),
    ],
)
def test_a_queue_position_is_an_english_ordinal(n: int, said: str) -> None:
    assert train.ordinal(n) == said


def test_a_description_fits_githubs_limit_on_one_line() -> None:
    assert train.status_description("held: a\n  b") == "held: a b"
    fits = "x" * 140
    assert train.status_description(fits) == fits
    cut = train.status_description("y" * 141)
    assert cut == "y" * 139 + "…"
    assert len(cut) == 140


def test_a_status_is_posted_on_the_exact_head_under_the_admitted_context(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    assert train.post_admitted("c" * 40, "pending", "queued, 2nd") is True
    assert gh.statuses == {"c" * 40: [("pending", "queued, 2nd")]}
    (call,) = gh.calls
    assert call[:5] == ("gh", "api", "-X", "POST", f"repos/{train.CONFIG.repo}/statuses/{'c' * 40}")
    assert gh.said == []


def test_a_failed_post_is_tried_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.failing["status"] = 1
    assert train.post_admitted("c" * 40, "success", "admitted for merge") is True
    assert gh.statuses == {"c" * 40: [ADMITTED]}
    assert len(gh.calls) == 2
    assert gh.said == []


def test_a_post_that_fails_twice_is_said_and_the_train_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shadow mode: the status decides nothing yet, so a post GitHub refuses
    never stops or holds a train; it is said, once, and left."""
    gh = FakeGitHub(monkeypatch)
    gh.failing["status"] = 10**6
    assert train.post_admitted("c" * 40, "failure", "held: is parked") is False
    assert len(gh.calls) == 2
    assert gh.statuses == {}
    (line,) = gh.said
    assert line.startswith(f"couldn't post merge-train/admitted failure on {'c' * 9} (")
    assert line.endswith("); going on: the status is advisory")
    assert "502" in line


def test_a_post_with_no_answer_is_said_and_the_train_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    real = gh.run

    def hang(args, **kwargs):
        if "/statuses/" in " ".join(args):
            raise train.subprocess.TimeoutExpired(args, train.GH_TIMEOUT_S)
        return real(args, **kwargs)

    monkeypatch.setattr(train.subprocess, "run", hang)
    assert train.post_admitted("c" * 40, "pending", "queued, 1st") is False
    assert len(gh.said) == 1


@pytest.mark.parametrize("sha", [None, ""])
def test_an_unknown_head_gets_no_status(sha: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    assert train.post_admitted(sha, "pending", "queued, 1st") is False
    assert gh.calls == []
    assert gh.said == []


# --- a batch ----------------------------------------------------------------------


@pytest.fixture
def receipt(tmp_path: Path) -> Receipt:
    return Receipt(tmp_path / "receipts" / "20261216-1430.json", {})


def head(n: int) -> str:
    return f"{n}" * 40


def test_a_batch_is_pending_until_each_pr_is_admitted_just_before_its_merge(
    receipt: Receipt, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([G])
    merged_when_admitted: list[list[int]] = []
    status = ops.status

    def record(member, state, description):
        if state == "success":
            merged_when_admitted.append(list(ops.merged))
        status(member, state, description)

    ops.status = record
    land_batch_held(_members(1, 2), [], ops, receipt)
    assert ops.statuses == [
        (1, head(1), "pending", "in batch 20261216-1430"),
        (2, head(2), "pending", "in batch 20261216-1430"),
        (1, head(1), *ADMITTED),
        (2, head(2), *ADMITTED),
    ]
    assert merged_when_admitted == [[], [1]]


def test_the_prs_after_a_batch_are_queued_in_landing_order(receipt: Receipt, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([G])
    ops.contains_tip = True
    ops.heads_now = {3: head(3), 4: head(4)}
    land_batch_held(_members(1, 2), _members(3, 4), ops, receipt)
    assert ops.statuses[:4] == [
        (1, head(1), "pending", "in batch 20261216-1430"),
        (2, head(2), "pending", "in batch 20261216-1430"),
        (3, head(3), "pending", "queued, 2nd"),
        (4, head(4), "pending", "queued, 3rd"),
    ]
    assert ops.statuses[4:] == [(n, head(n), *ADMITTED) for n in (1, 2, 3, 4)]


def test_singles_without_a_batch_are_queued_from_first(receipt: Receipt, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([])
    land_batch_held([], _members(3, 4), ops, receipt)
    assert ops.statuses == [
        (3, head(3), "pending", "queued, 1st"),
        (4, head(4), "pending", "queued, 2nd"),
    ]
    assert ops.single == [3, 4]


def test_a_pr_merged_directly_is_admitted_before_its_merge(receipt: Receipt, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([])
    ops.contains_tip = True
    ops.heads_now = {3: head(3)}
    merge = ops.merge

    def merge_after_admission(member):
        assert ops.statuses[-1] == (member.number, member.head, *ADMITTED)
        return merge(member)

    ops.merge = merge_after_admission
    land_batch_held([], _members(3), ops, receipt)
    assert ops.merged == [3]


def test_the_order_asked_for_and_why_reach_the_batch(receipt: Receipt, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([G])
    land_batch_held(_members(1, 2), _members(3), ops, receipt, order=[3, 1, 2], why={3: "conflicts with main"})
    rows = receipt.data["comparison"]["prs"]
    assert [row["pr"] for row in rows] == [3, 1, 2]
    assert rows[0]["why"] == "conflicts with main"


def test_a_dry_run_posts_nothing(receipt: Receipt, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([], dry_run=True)
    land_batch_held(_members(1, 2), _members(3), ops, receipt)
    assert ops.statuses == []


def test_a_dry_run_that_stops_posts_nothing(receipt: Receipt, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([], dry_run=True)
    ops.fail_local = True
    with pytest.raises(Stop, match="local batch gate failed"):
        land_batch_held(_members(1, 2), _members(3), ops, receipt)
    assert ops.statuses == []


def test_a_red_batch_holds_every_pr_it_didnt_merge(receipt: Receipt, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([R, R])
    with pytest.raises(Stop) as stopped:
        land_batch_held(_members(1, 2), [], ops, receipt)
    held = f"held: {stopped.value}"
    assert ops.statuses[2:] == [(1, head(1), "failure", held), (2, head(2), "failure", held)]


def test_a_stop_mid_batch_holds_only_the_prs_left(receipt: Receipt, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([G])
    ops.rereads[2] = _pr(number=2, headRefOid=head(2), labels=[{"name": "parked"}])
    with pytest.raises(Stop, match="#2 was parked") as stopped:
        land_batch_held(_members(1, 2), _members(3), ops, receipt)
    assert ops.statuses[3:] == [
        (1, head(1), *ADMITTED),
        (2, head(2), "failure", f"held: {stopped.value}"),
        (3, head(3), "failure", f"held: {stopped.value}"),
    ]


def test_a_batch_held_after_a_single_landed_leaves_the_landed_one_admitted(
    receipt: Receipt, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "say", lambda _: None)
    ops = FakeOps([])
    land_single = ops.land_single

    def land_then_stop(member):
        land_single(member)
        if member.number == 4:
            raise Stop("#4: failed checks")

    ops.land_single = land_then_stop
    with pytest.raises(Stop):
        land_batch_held([], _members(3, 4, 5), ops, receipt)
    assert [s for s in ops.statuses if s[2] == "failure"] == [
        (4, head(4), "failure", "held: #4: failed checks"),
        (5, head(5), "failure", "held: #4: failed checks"),
    ]


@pytest.fixture
def train_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "scratch" / "state" / "train.lock"
    monkeypatch.setattr(train, "TRAIN_LOCK", path)
    monkeypatch.setattr(train, "TRAIN_LOG", path.with_name("train.log"))
    monkeypatch.setattr(train, "RECEIPTS", tmp_path / "state" / "receipts")
    return path


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_refused_batch_holds_each_refused_pr_with_its_reasons(
    dry_run: bool, train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(1, "feat/1", head=head(1), draft=True, labels=["parked"])
    gh.open_pr(2, "feat/2", head=head(2))
    with pytest.raises(Stop, match="batch refused"):
        train.run_batch([1, 2], dry_run, ["--batch", "1", "2"])
    assert gh.statuses == ({} if dry_run else {head(1): [("failure", "held: is a draft; is parked")]})


# --- merge-train admit ------------------------------------------------------------


def receipts(tmp_path: Path) -> list[dict]:
    found = sorted((tmp_path / "state" / "receipts").glob("*"))
    assert all(re.fullmatch(r"\d{8}-\d{6}-admit-\d+\.json", p.name) for p in found), found
    return [json.loads(p.read_text()) for p in found]


def test_admit_posts_success_for_a_hand_merge_and_leaves_a_receipt(
    tmp_path: Path, train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/7", title="feat: a change", head=head(7))
    assert train.admit_main(["7"]) == 0
    assert gh.statuses == {head(7): [("success", "admitted for a hand merge")]}
    (receipt,) = receipts(tmp_path)
    at = datetime.fromisoformat(receipt.pop("at"))
    assert at.tzinfo is not None
    assert at.microsecond == 0
    assert receipt == {
        "format": 1,
        "kind": "admit",
        "pr": 7,
        "title": "feat: a change",
        "head": head(7),
        "admitted": True,
        "reasons": [],
        "status_posted": True,
    }
    assert gh.said[0] == "#7 admitted for a hand merge"
    assert gh.said[1].startswith("receipt ")


def test_admit_holds_the_train_lock_naming_itself(train_lock: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/7", head=head(7))
    holder: list[str] = []
    gh.on_read = lambda gh, number: holder.append(train_lock.read_text())
    assert train.admit_main(["7"]) == 0
    assert holder and holder[0].startswith("merge-train run admit 7 (pid ")


def test_admit_reads_the_reviews_the_train_has_said(
    tmp_path: Path, train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGitHub(monkeypatch)
    seen = tmp_path / "seen-reviews.json"
    seen.write_text(json.dumps({"seen": ["R1"]}))
    monkeypatch.setattr(train, "WATCH_STATE", seen)
    review = {"id": "R1", "author": {"login": "nledford"}, "state": "COMMENTED", "body": "", "commit": {"oid": head(7)}}
    gh.open_pr(7, "feat/7", head=head(7), reviews=[review])
    assert train.admit_main(["7"]) == 0
    gh.open_pr(8, "feat/8", head=head(8), reviews=[{**review, "id": "R2"}])
    assert train.admit_main(["8"]) == 1
    assert gh.status(head(8)) == ("failure", "held: unread review by nledford")
    assert len(receipts(tmp_path)) == 2


def test_admit_takes_a_stacked_pr_which_only_a_hand_merge_lands(
    tmp_path: Path, train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/7", head=head(7), base="feat/6", body="Stacked on #6")
    assert train.admit_main(["7"]) == 0
    assert gh.status(head(7)) == ("success", "admitted for a hand merge")


def test_admit_holds_a_pr_the_checks_refuse_and_says_why(
    tmp_path: Path, train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/7", head=head(7), labels=["parked"], draft=True)
    assert train.admit_main(["7"]) == 1
    assert gh.statuses == {head(7): [("failure", "held: is a draft; is parked")]}
    (receipt,) = receipts(tmp_path)
    assert (receipt["admitted"], receipt["reasons"], receipt["status_posted"]) == (
        False,
        ["is a draft", "is parked"],
        True,
    )
    assert gh.said[0] == "#7 held: is a draft; is parked"


def test_admit_fails_when_its_status_cant_be_posted(
    tmp_path: Path, train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The admission is the status: one GitHub never took admits nothing."""
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/7", head=head(7))
    gh.failing["status"] = 10**6
    assert train.admit_main(["7"]) == 1
    (receipt,) = receipts(tmp_path)
    assert (receipt["admitted"], receipt["status_posted"]) == (True, False)


@pytest.mark.parametrize("argv", [[], ["x"], ["7", "8"], ["-7"]])
def test_admit_takes_one_pr_number(
    argv: list[str], train_lock: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = FakeGitHub(monkeypatch)
    assert train.admit_main(argv) == 2
    assert gh.calls == []
    assert capsys.readouterr() == ("", train.ADMIT_USAGE + "\n")


def test_admit_refuses_while_a_merge_is_armed(
    train_lock: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/7", head=head(7))
    gh.open_pr(5, "feat/5", head=head(5), auto_merge=True)
    assert train.admit_main(["7"]) == 3
    assert gh.statuses == {}
    assert capsys.readouterr().err.startswith("train: STOP: auto-merge is on for #5")


def test_admit_stops_naming_the_read_that_keeps_failing(
    tmp_path: Path, train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/7", head=head(7))
    gh.failing["state"] = 10**6
    assert train.admit_main(["7"]) == 1
    assert gh.statuses == {}
    assert receipts(tmp_path) == []
    assert any(line.startswith("STOP: couldn't read #7's required check states") for line in gh.said)


def test_admit_stops_naming_the_pr_it_cant_read(
    tmp_path: Path, train_lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGitHub(monkeypatch)
    gh.open_pr(7, "feat/7", head=head(7))
    gh.failing["batch"] = 10**6
    assert train.admit_main(["7"]) == 1
    assert gh.said[-1] == "STOP: couldn't read #7 for 15 min; nothing was posted"
    assert gh.statuses == {}


def test_the_cli_runs_admit(monkeypatch: pytest.MonkeyPatch) -> None:
    from merge_train import cli

    seen: list[list[str]] = []
    monkeypatch.setattr(train, "admit_main", lambda argv: seen.append(argv) or 0)
    assert cli.main(["admit", "7"]) == 0
    assert seen == [["7"]]
