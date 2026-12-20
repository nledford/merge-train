"""The `merge-train` command: one subcommand per former script.

    merge-train run ARGS...            was  train.py ARGS...  (worktrees, --batch [--dry-run])
    merge-train run --test             the shipped test suite, against the installed package
    merge-train admit PR               admit one PR for a hand merge (the merge-train/admitted status)
    merge-train open-pr ARGS...        was  open_pr.py ARGS...
    merge-train verify ARGS...         was  verify.py ARGS...
    merge-train cr-wait ARGS...        was  cr_wait.py ARGS...
    merge-train review ARGS...         was  review.sh ARGS...
    merge-train second-review ARGS...  was  second-review.sh ARGS...

Each subcommand passes its arguments through unchanged, so `merge-train run --help`
prints train.py's usage and exits 2, as `train.py --help` did. Every subcommand
but cr-wait and `run --test` reads merge-train.toml first: from
$TRAIN_CONFIG, else $TRAIN_STATE_DIR/merge-train.toml, else ./merge-train.toml.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

from merge_train.config import ConfigError

HERE = Path(__file__).resolve().parent


# The test tools the self-test fetches, at uv.lock's versions (a test checks).
SELF_TEST_TOOLS = ("pytest==9.2.0", "pytest-bdd==9.0.1")


def self_test() -> int:
    """The shipped tests (unit, integration and features), run against the
    installed package with this interpreter. They read their own
    configuration (tests/merge-train.toml), never the user's."""
    env = {**os.environ, "PYTHONPATH": str(HERE.parent), "PYTHONDONTWRITEBYTECODE": "1"}
    command = (
        *("uvx", "--python", sys.executable, *(f"--with={tool}" for tool in SELF_TEST_TOOLS), "pytest"),
        *("-q", "-p", "no:cacheprovider", str(HERE / "tests")),
    )
    # Not the package's own folder: installed, it sits in uv's cache, where uv refuses to run.
    return subprocess.run(command, cwd=tempfile.gettempdir(), env=env, check=False).returncode


def _run(argv: list[str]) -> int:
    if argv == ["--test"]:
        return self_test()
    from merge_train import train

    return train.main(argv)


def _admit(argv: list[str]) -> int:
    from merge_train import train

    return train.admit_main(argv)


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
    """A packaged shell script, given merge-train.toml's settings in its
    environment: the state dir, the base branch, and the second review's
    model, cap and brief file (each empty when unset)."""

    def run(argv: list[str]) -> int:
        from merge_train import config

        loaded = config.load()
        env = {
            **os.environ,
            "TRAIN_STATE_DIR": str(loaded.state_dir),
            "TRAIN_BASE_BRANCH": loaded.base_branch,
            "TRAIN_SECOND_MODEL": loaded.second_model,
            "TRAIN_SECOND_CAP": loaded.second_cap,
            "TRAIN_SECOND_BRIEF": str(loaded.second_brief or ""),
        }
        return subprocess.run(("bash", str(HERE / name), *argv), env=env, check=False).returncode

    return run


COMMANDS: dict[str, Callable[[list[str]], int]] = {
    "run": _run,
    "admit": _admit,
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
    try:
        return command(args[1:])
    except ConfigError as error:
        print(f"merge-train: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
