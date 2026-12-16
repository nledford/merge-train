"""Open-PR slots, unparking and the review watch in train.py: `uv run --with pytest pytest tests`."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from merge_train import train
from merge_train.train import SLOT_LIMIT, Stop, pr_slots, refusal, unpark, unread


def pr(
    number: int, *labels: str, title: str = "", body: str = "", base: str = "main", head: str = "", draft: bool = False
) -> dict:
    return {
        "number": number,
        "title": title or f"feat: change {number}",
        "body": body,
        "isDraft": draft,
        "baseRefName": base,
        "headRefName": head or f"feat/{number}",
        "labels": [{"name": label} for label in labels],
    }


def counted(*numbers: int) -> list[dict]:
    return [pr(n) for n in numbers]


# --- pr_slots -------------------------------------------------------------------


def test_parked_prs_take_no_slot_and_drafts_do() -> None:
    slots = pr_slots([pr(1, draft=True), pr(2, "behaviour"), pr(3, "parked", "behaviour")])
    assert [p["number"] for p in slots.counted] == [1, 2]
    assert [p["number"] for p in slots.parked] == [3]
    assert slots.free == SLOT_LIMIT - 2


def test_free_slots_never_go_below_zero() -> None:
    assert pr_slots(counted(1, 2, 3, 4, 5)).free == 0


@pytest.mark.parametrize(
    ("parked", "groups"),
    [
        pytest.param([pr(1, "parked")], ((1,),), id="one parked PR is one group"),
        pytest.param(
            [pr(n, "parked", body="stacked on #2121\n\nCloses #1") for n in (2122, 2123, 2124)],
            ((2122, 2123, 2124),),
            id="the same stacked-on number is one stack",
        ),
        pytest.param(
            [
                pr(10, "parked", head="feat/a"),
                pr(11, "parked", base="feat/a", head="feat/b"),
                pr(12, "parked", base="feat/b"),
            ],
            ((10, 11, 12),),
            id="a chain of bases is one stack",
        ),
        pytest.param(
            [pr(10, "parked"), pr(11, "parked", body="stacked on #10\n\nCloses #1")],
            ((10, 11),),
            id="stacked on a parked PR joins its group",
        ),
        pytest.param(
            [pr(10, "parked"), pr(11, "parked")],
            ((10,), (11,)),
            id="two unrelated parked PRs are two groups",
        ),
        pytest.param(
            [pr(10, "parked", body="stacked on #1\n\nCloses #1"), pr(11, "parked", body="stacked on #2\n\nCloses #1")],
            ((10,), (11,)),
            id="stacks on different PRs are two groups",
        ),
    ],
)
def test_parked_groups(parked: list[dict], groups: tuple) -> None:
    assert pr_slots(parked).groups == groups


def test_two_parked_groups_are_a_violation() -> None:
    assert pr_slots([pr(10, "parked"), pr(11, "parked")]).too_many_parked
    assert not pr_slots([pr(10, "parked"), pr(11, "parked", body="stacked on #10\n\nCloses #1")]).too_many_parked


def test_a_counted_pr_based_on_a_parked_branch_stays_counted() -> None:
    slots = pr_slots([pr(10, "parked", head="feat/a"), pr(11, base="feat/a")])
    assert [p["number"] for p in slots.counted] == [11]
    assert slots.groups == ((10,),)


# --- refusal ----------------------------------------------------------------------


def test_a_fifth_counted_pr_is_refused_naming_the_four() -> None:
    reason = refusal(counted(1, 2, 3, 4), pr(0))
    assert reason is not None
    assert all(f"#{n} feat: change {n}" in reason for n in (1, 2, 3, 4))


def test_a_fourth_counted_pr_fits() -> None:
    assert refusal(counted(1, 2, 3), pr(0)) is None


def test_parked_prs_leave_room() -> None:
    parked = [pr(n, "parked", body="stacked on #9\n\nCloses #1") for n in (5, 6, 7, 8)]
    assert refusal([*counted(1, 2, 3), *parked], pr(0)) is None


def test_unparking_counts_the_pr_once() -> None:
    parked = pr(5, "parked")
    assert refusal([*counted(1, 2, 3), parked], pr(5)) is None
    assert refusal([*counted(1, 2, 3, 4), parked], pr(5)) is not None


def test_a_second_parked_group_is_refused() -> None:
    reason = refusal([pr(5, "parked")], pr(0, "parked"))
    assert reason is not None
    assert "#5" in reason


def test_a_parked_pr_may_join_the_parked_stack_or_start_the_first() -> None:
    assert refusal([pr(5, "parked")], pr(0, "parked", body="stacked on #5\n\nCloses #1")) is None
    assert refusal(counted(1, 2, 3, 4), pr(0, "parked")) is None


# --- unpark -----------------------------------------------------------------------


@pytest.fixture
def gh(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Records every `run` call and every `say` line; GitHub is never reached."""
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(train, "run", lambda *args, **_: calls.append(args) or "")
    monkeypatch.setattr(train, "say", lambda text: calls.append(("say", text)))
    return calls


def test_unpark_stops_with_slots_full_and_leaves_the_label(
    gh: list[tuple[str, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "open_prs", lambda: [*counted(1, 2, 3, 4), pr(7, "parked")])
    with pytest.raises(Stop, match=r"^slots full .*#1 .*#4 .*#7 stays parked"):
        unpark(7)
    assert gh == []


def test_unpark_removes_the_label_then_says_so(gh: list[tuple[str, ...]], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "open_prs", lambda: [*counted(1, 2, 3), pr(7, "parked", "behaviour")])
    unpark(7)
    assert gh == [
        ("gh", "pr", "edit", "7", "--repo", "nledford/Ladderback", "--remove-label", "parked"),
        ("say", "#7 unparked"),
    ]


def test_unpark_stops_when_the_open_prs_cant_be_listed(
    gh: list[tuple[str, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "open_prs", lambda: None)
    with pytest.raises(Stop):
        unpark(7)
    assert gh == []


# --- the review watch -------------------------------------------------------------

REQUIRED = {
    "nodes": [
        {
            "enforcement": "ACTIVE",
            "rules": {
                "nodes": [
                    {"type": "DELETION", "parameters": None},
                    {
                        "type": "REQUIRED_STATUS_CHECKS",
                        "parameters": {"requiredStatusChecks": [{"context": "Check (ubuntu-latest)"}]},
                    },
                ]
            },
        },
        {
            "enforcement": "DISABLED",
            "rules": {
                "nodes": [
                    {"type": "REQUIRED_STATUS_CHECKS", "parameters": {"requiredStatusChecks": [{"context": "Old"}]}}
                ]
            },
        },
    ]
}


def answer(*prs: dict) -> dict:
    return {"rulesets": REQUIRED, "pullRequests": {"nodes": list(prs)}}


def watched(number: int, reviews: Sequence[tuple[str, str, str]] = (), checks: Sequence[dict] = ()) -> dict:
    return {
        "number": number,
        "reviews": {"nodes": [{"id": i, "author": {"login": who}, "state": state} for i, who, state in reviews]},
        "commits": {"nodes": [{"commit": {"statusCheckRollup": {"contexts": {"nodes": list(checks)}}}}]},
    }


def run_check(id_: str, name: str, conclusion: str | None) -> dict:
    return {"id": id_, "name": name, "conclusion": conclusion}


def test_new_reviews_and_failed_required_checks_are_said_once() -> None:
    repo = answer(
        watched(5, [("r1", "coderabbitai", "COMMENTED")], [run_check("c1", "Check (ubuntu-latest)", "FAILURE")]),
        watched(7, [("r2", "nledford", "CHANGES_REQUESTED")]),
    )
    lines, seen = unread(repo, set())
    assert lines == [
        "unread review on #5 by coderabbitai (COMMENTED)",
        "#5 check failed: Check (ubuntu-latest)",
        "unread review on #7 by nledford (CHANGES_REQUESTED)",
    ]
    assert unread(repo, seen) == ([], seen)


def test_only_failed_required_checks_are_said() -> None:
    repo = answer(
        watched(
            5,
            checks=[
                run_check("c1", "Check (ubuntu-latest)", "SUCCESS"),
                run_check("c2", "Check (ubuntu-latest)", None),
                run_check("c3", "Lint", "FAILURE"),
                run_check("c4", "Old", "FAILURE"),
                {"id": "s1", "context": "Check (ubuntu-latest)", "state": "ERROR"},
            ],
        )
    )
    assert unread(repo, set())[0] == ["#5 check failed: Check (ubuntu-latest)"]


def test_a_failed_rerun_is_said_again() -> None:
    first = answer(watched(5, checks=[run_check("c1", "Check (ubuntu-latest)", "FAILURE")]))
    _, seen = unread(first, set())
    again = answer(watched(5, checks=[run_check("c2", "Check (ubuntu-latest)", "TIMED_OUT")]))
    assert unread(again, seen) == (["#5 check failed: Check (ubuntu-latest)"], {"c2"})


def test_a_pending_review_is_not_said() -> None:
    assert unread(answer(watched(5, [("r1", "nledford", "PENDING")])), set()) == ([], set())


def test_the_seen_set_forgets_closed_prs() -> None:
    _, seen = unread(answer(watched(5, [("r1", "a", "APPROVED")])), {"gone"})
    assert seen == {"r1"}


def test_watch_says_each_once_across_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    state = tmp_path / "state" / "seen-reviews.json"
    repo = answer(watched(5, [("r1", "coderabbitai", "COMMENTED")]))
    monkeypatch.setattr(train, "WATCH_STATE", state)
    monkeypatch.setattr(train, "say", said.append)
    monkeypatch.setattr(train, "gh_json", lambda *_: {"data": {"repository": repo}})
    for _ in range(2):
        monkeypatch.setattr(train, "watched_at", float("-inf"))
        train.watch()
    assert said == ["unread review on #5 by coderabbitai (COMMENTED)"]
    assert json.loads(state.read_text()) == {"seen": ["r1"]}


def test_watch_skips_a_round_on_a_gh_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = tmp_path / "seen-reviews.json"
    monkeypatch.setattr(train, "WATCH_STATE", state)
    monkeypatch.setattr(train, "watched_at", float("-inf"))
    monkeypatch.setattr(train, "gh_json", lambda *_: None)
    train.watch()
    assert not state.exists()
