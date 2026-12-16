"""Waits for an included CodeRabbit review before review.sh starts one.

CodeRabbit allows a few reviews per rolling hour (3 on 2026-12-14, lowered by its
fair-usage policy after heavy weeks). `coderabbit usage --agent` reports how many are
left; a review started with none left fails with "Rate limit exceeded" and is lost.

usage: cr_wait.py wait           # blocks until a review is available
       cr_wait.py limited <file> # exit 0 if that CodeRabbit output was rate-limited
"""

import json
import subprocess
import sys
import time

RECHECK_MIN_S = 60
RECHECK_MAX_S = 600
# A usage call that keeps failing never blocks a review for longer than this.
GIVE_UP_AFTER_FAILURES = 3


def usage_event(text: str) -> dict | None:
    """The usage status line from `coderabbit usage --agent`, if any."""
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("phase") == "usage":
            return event
    return None


def wait_seconds(event: dict | None) -> int | None:
    """Seconds to wait before checking again; 0 when a review is available now.

    None when the usage can't be read, so the caller decides (it gives up waiting
    after a few failures rather than block reviews on a broken usage call).
    """
    if event is None:
        return None
    included = event.get("includedReviews")
    if not isinstance(included, dict) or included.get("state") != "available":
        return None
    remaining = included.get("remaining")
    if not isinstance(remaining, int):
        return None
    if remaining > 0:
        return 0
    full_ms = included.get("fullCapacityInMs")
    # The next review frees when the oldest ages out, which usage doesn't report;
    # full capacity is an upper bound, so check again within it.
    if not isinstance(full_ms, int) or full_ms <= 0:
        return RECHECK_MIN_S
    return max(RECHECK_MIN_S, min(RECHECK_MAX_S, full_ms // 1000))


def rate_limited(text: str) -> bool:
    return "Rate limit exceeded" in text or "You’ve used all" in text or "You've used all" in text


def read_usage() -> dict | None:
    try:
        done = subprocess.run(
            ("coderabbit", "usage", "--agent"), capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return usage_event(done.stdout)


def wait() -> int:
    failures = 0
    while True:
        seconds = wait_seconds(read_usage())
        if seconds == 0:
            return 0
        if seconds is None:
            failures += 1
            if failures >= GIVE_UP_AFTER_FAILURES:
                print("review: CodeRabbit usage unreadable; starting anyway", flush=True)
                return 0
            seconds = RECHECK_MIN_S
        print(f"review: no CodeRabbit review left this hour; checking again in {seconds} s", flush=True)
        time.sleep(seconds)


def main(argv: list[str]) -> int:
    if argv[1:] == ["wait"]:
        return wait()
    if len(argv) == 3 and argv[1] == "limited":
        with open(argv[2], encoding="utf-8", errors="replace") as file:
            return 0 if rate_limited(file.read()) else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
