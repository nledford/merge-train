"""Checks a pull request title or commit subject: `just check-pr-title TITLE`.

The squash commit's subject is the PR's title, so it must be a Conventional
Commit: `type(scope)!: summary`, with a known type, a summary that starts
lowercase and doesn't end with a period, and 72 characters at most. CI's
`Pull request title` job and the commit-msg hook (.githooks/) run this.

Exit 0 when the title passes, 1 with the reason when it doesn't, 2 on usage.
"""

import re
import sys

TYPES = ("feat", "fix", "docs", "test", "refactor", "chore", "ci", "build", "perf", "style", "revert")
TITLE = re.compile(rf"(?P<type>{'|'.join(TYPES)})(\([a-z0-9][a-z0-9._/-]*\))?!?: (?P<summary>.+)")
MAX_LENGTH = 72


def problems(title: str) -> list[str]:
    """Why `title` isn't a Conventional Commit subject this project takes; none when it is."""
    found = []
    if len(title) > MAX_LENGTH:
        found.append(f"it is {len(title)} characters long, over {MAX_LENGTH}")
    match = TITLE.fullmatch(title)
    if match is None:
        found.append(f"it doesn't start with one of {', '.join(TYPES)}, an optional (scope) and ': '")
        return found
    summary = match.group("summary")
    if summary != summary.strip():
        found.append("the summary starts or ends with a space")
    if summary[:1].isupper():
        found.append("the summary starts with a capital letter")
    if summary.endswith("."):
        found.append("the summary ends with a period")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    found = problems(argv[0].splitlines()[0] if argv[0] else "")
    for problem in found:
        print(f"title refused: {problem}: {argv[0]!r}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
