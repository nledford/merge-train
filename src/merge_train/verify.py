"""Verify a branch after an agent built it (memory 341).

usage: verify.py WORKTREE [--last SUBJECT] [--base REF] [--only STEPS] [--skip STEPS]
                 [--acceptance RE] [--e2e RE] [--ui ENGINE:RE] [--keep-going]

Agents build; the lead verifies. An agent's brief names the last commit it may
make (`--last`); this script refuses a branch that went past it, has a wip: or
fixup! commit, or left the main checkout dirty, then runs the long checks one
at a time and stops at the first failure:

  guard → lint → red-first (when the first commit is test:) → mutants (when
  .rs files changed) → acceptance/e2e/ui scenarios (when asked) → quick-ci

Each line starts "verify: "; "verify: STOP" means a check failed. The report
for the PR body is written to <state dir>/verify/<worktree>.md. The steps run
Ladderback's recipes (a Rust workspace's); making them configurable is
tracked in the plugin issues.
Exit 0 when every step passed, 1 on a failure, 2 on bad arguments.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from merge_train.train import CONFIG, ORIGIN_MAIN, ROOT, SCRATCH, WORKTREES, heavy_lock, wait_idle

OUT = SCRATCH / "verify"
STEPS = ("guard", "lint", "red-first", "mutants", "acceptance", "e2e", "ui", "quick-ci")
KINDS = ("feat", "fix", "test", "docs", "refactor", "chore", "ci", "perf", "build", "style", "l10n")
CONVENTIONAL = re.compile(rf"^({'|'.join(KINDS)})(\([^)]+\))?!?: \S")
UNFINISHED = re.compile(r"^(wip[:!]|fixup! |squash! |amend! )", re.IGNORECASE)


class Failed(Exception):
    """A step failed; the message says why, quoting the recipe's own words."""


def say(text: str) -> None:
    print(f"verify: {text} ({datetime.now():%H:%M})", flush=True)


def git(wt: Path, *args: str) -> str:
    done = subprocess.run(
        ("git", "-C", str(wt), *args), capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL
    )
    if done.returncode != 0:
        raise Failed(f"git {' '.join(args[:2])}: {done.stderr.strip()[-300:]}")
    return done.stdout.strip()


# --- decisions, kept pure so tests/ covers them -------------------------------


def judge_commits(subjects: Sequence[str], last: str | None) -> list[str]:
    """Problems with base..HEAD, oldest first: unfinished or unconventional
    commits, and a HEAD that isn't the checkpoint the brief named."""
    problems = []
    if not subjects:
        return ["no commits above the base"]
    for s in subjects:
        if UNFINISHED.match(s):
            problems.append(f"unfinished commit: {s!r}")
        elif not CONVENTIONAL.match(s):
            problems.append(f"not a Conventional Commit: {s!r}")
    if last is not None and subjects[-1] != last:
        if last in subjects:
            extra = subjects[subjects.index(last) + 1 :]
            problems.append(f"went past the checkpoint {last!r}: {len(extra)} more commit(s), first {extra[0]!r}")
        else:
            problems.append(f"the checkpoint {last!r} isn't on the branch; HEAD is {subjects[-1]!r}")
    return problems


def tracked_changes(status: str) -> list[str]:
    """`git status --short` lines for tracked files (untracked `??` ignored)."""
    return [line for line in status.splitlines() if line.strip() and not line.startswith("??")]


def wants_red_first(subjects: list[str]) -> bool:
    return bool(subjects) and subjects[0].startswith("test")


def touches_rust(paths: list[str]) -> bool:
    return any(p.endswith((".rs", "Cargo.toml")) for p in paths)


SIZE_SIGNAL = 600  # changed production lines before a split check (development.md §13.8)
PR_SIZE = re.compile(r"^pr-size: (\d+) changed production lines", re.MULTILINE)


def parse_pr_size(out: str) -> int | None:
    """The count `just pr-size` prints (`scripts/pr-size.ts`, #2340), or None
    when its output holds no count."""
    m = PR_SIZE.search(out)
    return int(m.group(1)) if m else None


def pr_size(wt: Path, base: str) -> int | None:
    """Changed production lines against `base`, counted by the repository's own
    `scripts/pr-size.ts`, so this report and `just pr-size` give one number.
    None when the branch predates the script or the count fails."""
    if not (wt / "scripts" / "pr-size.ts").is_file():
        return None
    out = subprocess.run(
        ("node", "scripts/pr-size.ts", base),
        cwd=wt,
        stdin=subprocess.DEVNULL,
        check=False,
        capture_output=True,
        text=True,
    )
    return parse_pr_size(out.stdout) if out.returncode == 0 else None


# Numbered files that two open branches can both add (rule 289; development.md §13.7.7).
NUMBERED = (re.compile(r"^docs/design/decisions/(\d+)-[^/]+\.md$"), re.compile(r"^migrations/(\d+)_[^/]+\.sql$"))


def number_clashes(added: list[str], on_main: list[str]) -> list[str]:
    """Files the branch adds whose number `main` already has under another name."""
    taken: dict[tuple[int, str], str] = {}
    for path in on_main:
        for i, pattern in enumerate(NUMBERED):
            m = pattern.match(path)
            if m:
                taken[(i, m.group(1).lstrip("0") or "0")] = path
    clashes = []
    for path in added:
        for i, pattern in enumerate(NUMBERED):
            m = pattern.match(path)
            other = taken.get((i, m.group(1).lstrip("0") or "0")) if m else None
            if other and other != path:
                clashes.append(f"{path} takes the number of {other} on main: renumber it and its references")
    return clashes


def golden_files(paths: list[str]) -> list[str]:
    return [p for p in paths if "/golden/" in p]


SHARED_UI = ("crates/web/src/components/", "crates/web/src/gallery/", "crates/web/src/gallery.rs")


def ui_coverage(paths: list[str], ui: str | None) -> tuple[str | None, str | None]:
    """(problem, warning) for the `@ui` run asked for (rule 294): a shared
    component or the gallery needs the whole suite, not a `--name` subset; any
    other web change with no `@ui` run at all is worth a warning."""
    shared = [p for p in paths if p.startswith(SHARED_UI)]
    if shared and (ui is None or ":" in ui):
        return (
            f"{shared[0]} is a shared component or the gallery: run the whole suite, "
            "--ui chromium, not a --name subset or none (rule 294)"
        ), None
    if ui is None and any(p.startswith("crates/web/") for p in paths):
        return None, "crates/web changed but no --ui run was asked for"
    return None, None


def minutes(seconds: float) -> str:
    """A step's time for the report: `42 s` under a minute, else `7.5 min`."""
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.1f} min"


@dataclass
class Mutants:
    tested: int = 0
    caught: int = 0
    unviable: int = 0
    missed: int = 0
    timeouts: int = 0
    found: bool = False

    def ok(self) -> bool:
        return self.found and self.missed == 0 and self.timeouts == 0

    def __str__(self) -> str:
        return (
            f"{self.tested} tested, {self.caught} caught, {self.unviable} unviable, "
            f"{self.missed} missed, {self.timeouts} timeouts"
        )


def parse_mutants(log: str) -> Mutants:
    """cargo-mutants' summary lines, summed: "N mutants tested in T: A caught, B unviable, C missed, D timeouts".

    `just mutants` runs cargo-mutants twice when a branch adds a crate to the
    gate (the whole crate, then the diff), so the log holds two summaries.
    """
    m = Mutants()
    lines = [line for line in log.splitlines() if re.search(r"\d+ mutants? tested", line)]
    if not lines:
        nothing = re.search(r"(?im)^.*(no mutants|0 mutants|nothing to mutate).*$", log)
        if nothing:
            m.found = True
        return m
    m.found = True
    for line in lines:
        head = re.search(r"(\d+) mutants? tested", line)
        m.tested += int(head.group(1)) if head else 0
        for count, word in re.findall(r"(\d+) (caught|unviable|missed|timeouts?)", line):
            attr = "timeouts" if word.startswith("timeout") else word
            setattr(m, attr, getattr(m, attr) + int(count))
    return m


def red_first_greens(log: str) -> list[str]:
    """Every line red-first prints with GREEN, exactly as printed (memory 163)."""
    return [line.rstrip() for line in log.splitlines() if re.search(r"\bGREEN\b", line)]


def red_first_reds(log: str) -> int:
    return sum(1 for line in log.splitlines() if line.startswith("red "))


FAILURE = re.compile(r"error(\[|:)|FAIL \[|\bfailed\b|matches no mutant|\bGREEN\b|MISSED|TIMEOUT")
PASSED = re.compile(r"^\s*(✔|ok\b|PASS\b|test .* \.\.\. ok)")


def is_failure_line(line: str) -> bool:
    """A line worth quoting from a failed recipe: not a passing test whose
    name happens to say "failed"."""
    return bool(FAILURE.search(line)) and not PASSED.match(line)


def scenario_summary(log: str) -> str:
    """The last cucumber "N scenarios (…)" line, and the skip list's verdict."""
    found = [line.strip() for line in log.splitlines() if re.match(r"^\s*\d+ scenarios? \(", line)]
    skipped = [line.strip() for line in log.splitlines() if line.startswith("Skipped tests:")]
    return "; ".join(filter(None, [found[-1] if found else "", skipped[-1] if skipped else ""]))


def quick_ci_summary(log: str) -> str:
    tests = [line.strip() for line in log.splitlines() if "tests run:" in line]
    return "; ".join(filter(None, [tests[-1] if tests else "", scenario_summary(log)]))


# --- steps ---------------------------------------------------------------------


@dataclass
class Run:
    wt: Path
    base: str
    subjects: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    production: int = 0
    report: list[str] = field(default_factory=list)

    def note(self, step: str, text: str) -> None:
        self.report.append(f"- **{step}:** {text}")
        say(f"{step}: {text}")


def worktree_env(wt: Path, inherited: Mapping[str, str]) -> dict[str, str]:
    """The environment for a worktree's builds: its own target (`[gates]
    target_env`), whatever the calling shell exported. A target shared
    between worktrees lets Cargo reuse another branch's `api` by mtime
    (2026-12-08)."""
    return {**inherited, CONFIG.target_env: str(wt / "target")} if CONFIG.target_env else dict(inherited)


def recipe(run: Run, step: str, *args: str) -> str:
    """Run a just recipe with stdin closed in the worktree's own target,
    logging to verify/<wt>-<step>.log."""
    log_path = OUT / f"{run.wt.name}-{step}.log"
    wait_idle(say)
    with log_path.open("w") as log:
        code = subprocess.run(
            ("just", *args),
            cwd=run.wt,
            env=worktree_env(run.wt, os.environ),
            stdin=subprocess.DEVNULL,
            check=False,
            stdout=log,
            stderr=subprocess.STDOUT,
        ).returncode
    text = log_path.read_text(errors="replace")
    if code == 0:
        return text
    tail = [line for line in text.splitlines() if is_failure_line(line)][-10:]
    raise Failed(f"{step} failed (log {log_path}):\n  " + "\n  ".join(tail), text)


def guard(run: Run, last: str | None, ui: str | None) -> None:
    problems = []
    main_dirty = tracked_changes(git(ROOT, "status", "--short"))
    if main_dirty:
        problems.append("the main checkout has tracked changes (an agent stray?): " + ", ".join(main_dirty[:5]))
    wt_dirty = tracked_changes(git(run.wt, "status", "--short"))
    if wt_dirty:
        problems.append("the worktree has uncommitted changes, which no check would cover: " + ", ".join(wt_dirty[:5]))
    problems += judge_commits(run.subjects, last)
    added = git(run.wt, "diff", "--name-only", "--diff-filter=A", f"{run.base}...HEAD").splitlines()
    on_main = git(run.wt, "ls-tree", "-r", "--name-only", run.base, "docs/design/decisions", "migrations").splitlines()
    problems += number_clashes(added, on_main)
    ui_problem, ui_warning = ui_coverage(run.paths, ui)
    if ui_problem:
        problems.append(ui_problem)
    if problems:
        raise Failed("guard:\n  " + "\n  ".join(problems))
    run.note("guard", f"{len(run.subjects)} commits on {run.base}, HEAD {run.subjects[-1]!r}; main checkout clean")
    behind = int(git(run.wt, "rev-list", "--count", f"HEAD..{run.base}"))
    if behind:
        merge_base = git(run.wt, "merge-base", "HEAD", run.base)
        out = (
            subprocess.run(
                (*CONFIG.changed_paths, merge_base, run.base),
                cwd=run.wt,
                capture_output=True,
                text=True,
                check=False,
                stdin=subprocess.DEVNULL,
            ).stdout
            if CONFIG.changed_paths
            else ""
        )
        kind = "docs only" if "docs-only=true" in out else "code too: rebase before trusting this run"
        run.note("base", f"{behind} commit(s) behind {run.base} ({kind})")
    if ui_warning:
        run.note("ui", ui_warning)
    golden = golden_files(run.paths)
    if golden:
        run.note("golden", f"golden files changed ({', '.join(golden[:3])}): the PR body must say why (rule 86)")
    if run.production > SIZE_SIGNAL:
        run.note(
            "size",
            f"{run.production} changed production lines, over the {SIZE_SIGNAL}-line "
            "signal: check the split, or say in the body why it can't be split (§13.8)",
        )


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="verify.py")
    p.add_argument("worktree")
    p.add_argument("--last", help="the commit subject the brief's checkpoint names")
    p.add_argument("--base", default=ORIGIN_MAIN)
    p.add_argument("--only", help="comma-separated steps to run")
    p.add_argument("--skip", default="", help="comma-separated steps to leave out")
    p.add_argument("--acceptance")
    p.add_argument("--e2e")
    p.add_argument("--ui", help="ENGINE:REGEX, e.g. chromium:Log")
    p.add_argument("--keep-going", action="store_true")
    a = p.parse_args(argv)

    wt = Path(a.worktree)
    if not wt.is_absolute():
        wt = WORKTREES / wt
    if not (wt / ".git").exists():
        print(f"verify: no worktree at {wt}", file=sys.stderr)
        return 2
    chosen = set(a.only.split(",")) if a.only else set(STEPS)
    chosen -= set(filter(None, a.skip.split(",")))
    unknown = chosen - set(STEPS)
    if unknown:
        print(f"verify: unknown steps {sorted(unknown)}; known: {', '.join(STEPS)}", file=sys.stderr)
        return 2
    OUT.mkdir(exist_ok=True)
    # The whole run holds the lock, so two runs' steps never interleave, and
    # what it checks is read only once the lock is held.
    with heavy_lock(f"verify.py {wt.name}", say):
        return verify(a, wt, chosen)


def verify(a: argparse.Namespace, wt: Path, chosen: set[str]) -> int:
    subprocess.run(("git", "-C", str(wt), "fetch", "-q", "origin"), stdin=subprocess.DEVNULL, check=False)
    run = Run(wt, a.base)
    head = git(wt, "rev-parse", "--short", "HEAD")
    run.subjects = git(wt, "log", "--reverse", "--format=%s", f"{a.base}..HEAD").splitlines()
    run.paths = git(wt, "diff", "--name-only", f"{a.base}...HEAD").splitlines()
    size = pr_size(wt, a.base)
    if size is None:
        run.note("size", "`just pr-size` gave no count (a base before #2340?): rebase, then count again")
    run.production = size or 0
    failures = []
    timings: list[str] = []

    def step(name: str, action) -> None:
        if name not in chosen:
            return
        started = time.monotonic()
        try:
            action()
        except Failed as e:
            failures.append(name)
            run.report.append(f"- **{name}: FAILED.** {e.args[0]}")
            say(f"STOP {e.args[0]}")
            if not a.keep_going:
                raise
        finally:
            timings.append(f"{name} {minutes(time.monotonic() - started)}")

    def lint() -> None:
        recipe(run, "lint", "lint")
        run.note("lint", "passed")

    def red_first() -> None:
        if not wants_red_first(run.subjects):
            run.note("red-first", "not run: the first commit isn't a test: commit")
            return
        try:
            text = recipe(run, "red-first", "red-first", a.base)
        except Failed as e:
            greens = red_first_greens(e.args[1] if len(e.args) > 1 else "")
            raise Failed(
                "red-first failed"
                + ("; GREEN lines, as printed:\n  " + "\n  ".join(greens) if greens else f": {e.args[0]}")
            ) from None
        greens = red_first_greens(text)
        if greens:
            raise Failed("red-first printed GREEN:\n  " + "\n  ".join(greens))
        run.note("red-first", f"{red_first_reds(text)} red, 0 GREEN")

    def mutants() -> None:
        if not touches_rust(run.paths):
            run.note("mutants", "not run: no Rust changed")
            return
        try:
            text = recipe(run, "mutants", "mutants", a.base, "--jobs", "4")
        except Failed as e:
            m = parse_mutants(e.args[1] if len(e.args) > 1 else "")
            raise Failed(f"mutants: {m}" if m.found else e.args[0]) from None
        m = parse_mutants(text)
        if not m.ok():
            raise Failed(f"mutants: {m}" if m.found else "mutants: no summary line in the log")
        run.note("mutants", str(m))

    def scenarios(name: str, recipe_name: str, extra: list[str]) -> None:
        text = recipe(run, name, recipe_name, *extra)
        run.note(name, scenario_summary(text) or "passed")

    def quick_ci() -> None:
        text = recipe(run, "quick-ci", "quick-ci")
        run.note("quick-ci", quick_ci_summary(text))

    say(f"{wt.name} at {head}: {', '.join(s for s in STEPS if s in chosen)}")
    try:
        step("guard", lambda: guard(run, a.last, a.ui))
        step("lint", lint)
        step("red-first", red_first)
        step("mutants", mutants)
        if a.acceptance:
            step("acceptance", lambda: scenarios("acceptance", "test-acceptance", ["--name", a.acceptance]))
        if a.e2e:
            step("e2e", lambda: scenarios("e2e", "test-e2e", ["--name", a.e2e]))
        if a.ui:
            engine, _, regex = a.ui.partition(":")
            step("ui", lambda: scenarios("ui", "test-ui", [engine, *(["--name", regex] if regex else [])]))
        step("quick-ci", quick_ci)
    except Failed:
        pass
    finally:
        now = git(wt, "rev-parse", "--short", "HEAD")
        moved = f"\n\nThe branch moved during the run ({head} → {now}): rerun." if now != head else ""
        report = OUT / f"{wt.name}.md"
        report.write_text(
            f"Checks on `{head}` ({datetime.now():%Y-%m-%d %H:%M}), base `{a.base}`:\n\n"
            + "\n".join(run.report)
            + f"\n\nTimes: {', '.join(timings)}."
            + moved
            + "\n"
        )
        say(f"report {report}")
    if failures:
        return 1
    say("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
