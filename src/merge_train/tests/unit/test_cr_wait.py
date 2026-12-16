"""When review.sh waits for an included CodeRabbit review: `uv run --with pytest pytest tests`."""

import json

from merge_train.cr_wait import RECHECK_MAX_S, RECHECK_MIN_S, rate_limited, usage_event, wait_seconds


def usage(remaining: int, full_ms: int = 3_549_031, state: str = "available") -> dict:
    return {
        "type": "status",
        "phase": "usage",
        "includedReviews": {
            "state": state,
            "limit": 3,
            "remaining": remaining,
            "fullCapacityInMs": full_ms,
            "rollingWindowMs": 3_600_000,
        },
    }


def test_the_usage_line_is_found_among_the_clis_other_output() -> None:
    text = "Tip: install skills\nError while flushing PostHog\n" + json.dumps(usage(2)) + "\n"
    assert usage_event(text) == usage(2)


def test_output_without_a_usage_line_reads_as_unknown() -> None:
    assert usage_event("{not json\n" + json.dumps({"phase": "review"})) is None


def test_a_review_left_starts_at_once() -> None:
    assert wait_seconds(usage(1)) == 0


def test_none_left_waits_no_longer_than_the_recheck_cap() -> None:
    assert wait_seconds(usage(0)) == RECHECK_MAX_S


def test_none_left_with_full_capacity_soon_checks_then_but_not_in_a_tight_loop() -> None:
    assert wait_seconds(usage(0, full_ms=200_000)) == 200
    assert wait_seconds(usage(0, full_ms=5_000)) == RECHECK_MIN_S


def test_unreadable_usage_is_unknown_not_a_wait() -> None:
    assert wait_seconds(None) is None
    assert wait_seconds(usage(0, state="unavailable")) is None


def test_a_rate_limited_review_is_recognized() -> None:
    assert rate_limited("…\nRate limit exceeded\n")
    assert rate_limited("**Limit details:** You’ve used all 3 included reviews currently available.")
    assert not rate_limited('{"type":"finding","severity":"minor"}')
