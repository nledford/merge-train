"""Open a PR as a draft, only when it fits the open-PR limit.

usage: open_pr.py --worktree W --body-file F [--milestone M] [--label L]...

At most `[slots] limit` open PRs count, every one but those labeled parked
(`[labels] parked`), and at most one parked group (one PR or one stack) is
open (option C, 2026-12-10). This refuses a PR that wouldn't fit, naming the
PRs in the way. Otherwise it checks the title with `[gates] title` when one
is configured, pushes the branch (stopping when the push bypassed a rule),
and opens the PR as a draft titled with the head commit's subject unless the
body or --title names one. W is a worktree name under the worktrees folder
(`[paths] worktrees`) or a path.

Each line starts "open_pr: ". Exit 0 when the PR is open, 1 when a step
failed, 2 on bad arguments or no free slot.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from merge_train.train import CONFIG, MAIN, WORKTREES, open_prs, refusal


def say(text: str) -> None:
    print(f"open_pr: {text}", flush=True)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="open_pr.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--body-file", required=True, type=Path)
    parser.add_argument("--milestone")
    parser.add_argument("--base", help=f"the branch a stacked PR sits on (default: {MAIN})")
    parser.add_argument("--title", help="the PR title (default: the head commit's subject)")
    parser.add_argument("--label", action="append", default=[])
    return parser.parse_args(argv)


def worktree(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else WORKTREES / name


def git(wt: Path, *args: str) -> str:
    done = subprocess.run(
        ("git", "-C", str(wt), *args), capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def new_pr(title: str, body: str, branch: str, labels: list[str]) -> dict:
    """The PR about to open, in `gh pr list --json`'s shape, for the slot count;
    number 0, which no GitHub PR has."""
    return {
        "number": 0,
        "title": title,
        "body": body,
        "isDraft": True,
        "baseRefName": MAIN,
        "headRefName": branch,
        "labels": [{"name": label} for label in labels],
    }


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    wt = worktree(args.worktree)
    if not wt.is_dir():
        say(f"no worktree at {wt}")
        return 2
    if not args.body_file.is_file():
        say(f"no body file at {args.body_file}")
        return 2
    # A body that names its title (`<!-- Title: … -->`, the drafts' first line,
    # or a `# …` heading there) wins over the head commit's subject, which is
    # often a docs or fix-up commit. The heading is the title, not the body's,
    # so it is left out of what the PR shows.
    text = args.body_file.read_text()
    named = re.match(r"<!-- Title: (.+?) -->", text)
    heading = re.match(r"# (.+)\n", text)
    body_file = args.body_file
    if heading:
        body_file = args.body_file.with_name(f"{args.body_file.stem}.posted.md")
        body_file.write_text(text[heading.end() :].lstrip("\n"))
    named_title = (named and named.group(1)) or (heading and heading.group(1).strip())
    title = args.title or named_title or git(wt, "log", "-1", "--format=%s")
    branch = git(wt, "branch", "--show-current")
    if not title or not branch:
        say(f"{wt.name}: no head commit or not on a branch")
        return 2

    prs = open_prs()
    if prs is None:
        say("couldn't list the open PRs to count slots")
        return 1
    reason = refusal(prs, new_pr(title, body_file.read_text(), branch, args.label))
    if reason:
        say(f"refused: {reason}")
        return 2

    if CONFIG.title_check:
        checked = subprocess.run(
            (*CONFIG.title_check, title), cwd=wt, capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL
        )
        if checked.returncode:
            say(f"title refused: {(checked.stdout + checked.stderr).strip()[-600:]}")
            return 1

    pushed = subprocess.run(
        ("git", "-C", str(wt), "push", "-u", "origin", "HEAD"),
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    output = (pushed.stdout + pushed.stderr).strip()
    if pushed.returncode or "Bypassed" in output:
        say(f"push failed or bypassed a rule; no PR opened: {output[-300:]}")
        return 1

    create = [
        "gh",
        "pr",
        "create",
        "--repo",
        CONFIG.repo,
        "--draft",
        "--title",
        title,
        "--body-file",
        str(body_file.resolve()),
    ]
    if args.base:
        create += ["--base", args.base]
    if args.milestone:
        create += ["--milestone", args.milestone]
    for label in args.label:
        create += ["--label", label]
    made = subprocess.run(create, cwd=wt, capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL)
    if made.returncode:
        say(f"gh pr create failed: {(made.stderr or made.stdout).strip()[-300:]}")
        return 1
    say(f"opened {made.stdout.strip()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
