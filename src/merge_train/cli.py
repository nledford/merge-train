"""The `merge-train` command: one subcommand per former script.

    merge-train run ARGS...            was  train.py ARGS...  (worktrees, --batch [--dry-run], --test)
    merge-train open-pr ARGS...        was  open_pr.py ARGS...
    merge-train verify ARGS...         was  verify.py ARGS...
    merge-train cr-wait ARGS...        was  cr_wait.py ARGS...
    merge-train review ARGS...         was  review.sh ARGS...
    merge-train second-review ARGS...  was  second-review.sh ARGS...

Each subcommand passes its arguments through unchanged, so `merge-train run --help`
prints train.py's usage and exits 2, as `train.py --help` did.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path


def _run(argv: list[str]) -> int:
    from merge_train import train

    return train.main(argv)


def _open_pr(argv: list[str]) -> int:
    from merge_train import open_pr

    return open_pr.main(argv)


def _verify(argv: list[str]) -> int:
    from merge_train import verify

    return verify.main(argv)


def _cr_wait(argv: list[str]) -> int:
    from merge_train import cr_wait

    return cr_wait.main(["cr_wait.py", *argv])


def _script(name: str) -> Callable[[list[str]], int]:
    def run(argv: list[str]) -> int:
        return subprocess.run(("bash", str(Path(__file__).resolve().parent / name), *argv), check=False).returncode

    return run


COMMANDS: dict[str, Callable[[list[str]], int]] = {
    "run": _run,
    "open-pr": _open_pr,
    "verify": _verify,
    "cr-wait": _cr_wait,
    "review": _script("review.sh"),
    "second-review": _script("second-review.sh"),
}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in {"-h", "--help"}:
        print(__doc__)
        return 0 if args else 2
    if args[0] == "--version":
        print(f"merge-train {version('merge-train')}")
        return 0
    command = COMMANDS.get(args[0])
    if command is None:
        print(f"merge-train: unknown subcommand {args[0]!r}\n{__doc__}", file=sys.stderr)
        return 2
    return command(args[1:])


if __name__ == "__main__":
    sys.exit(main())
