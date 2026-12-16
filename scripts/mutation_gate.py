"""Mutation testing with mutmut: `just mutants [base]` and `just mutants-full`.

With a BASE (default origin/main), only the mutants on lines the branch
changed since its merge base with BASE are tested, working-tree changes
included, as cargo-mutants' `--in-diff` does; with --full, every mutant in
src/merge_train (the tests excepted, pyproject.toml's [tool.mutmut]).
Further arguments go to `mutmut run` (`--max-children 4`).

mutmut copies each function once per mutant (`<module>.x_<function>__mutmut_<n>`,
a method's `<module>.xǁ<Class>ǁ<method>__mutmut_<n>`) beside the original
(`…__mutmut_orig`) in mutants/, and records each copy's lines in a `.spans`
file. A mutant's line is the first line where its copy differs from the
original; one whose copy has a different number of lines counts as changed.
Module-level code isn't mutated.

Every selected mutant must be killed (or time out, which is a kill): one that
survives, or that no test reaches, is a behavior no test asserts. A mutant no
behavior can tell apart is excluded with `# pragma: no mutate` on its line and
a comment saying why.

Exit 0 when every selected mutant was caught, 1 otherwise, 2 on bad arguments.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

SOURCE = "src/merge_train/"
TESTS = "src/merge_train/tests/"
MUTANTS = Path("mutants")
BASELINE = Path("mutants-baseline.txt")
CAUGHT = {"killed", "timeout"}
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
RESULT = re.compile(r"^\s+(\S+): (.+)$")
VARIANT = re.compile(r"^(?P<stem>.+)__mutmut_(?P<n>\d+|orig)$")
# A name no function has: `mutmut run` with it generates every mutant, then
# stops on "nothing matches" without testing any.
GENERATE_ONLY = "merge_train.x_mutants_generate_only__mutmut_1"


def git(*args: str) -> str:
    done = subprocess.run(("git", *args), capture_output=True, text=True, check=False)
    if done.returncode:
        raise SystemExit(f"mutants: `git {' '.join(args[:2])}` failed: {done.stderr.strip()[-300:]}")
    return done.stdout


def changed_lines(diff: str) -> set[int]:
    """The new file's lines a `git diff -U0` of one file touches; a pure
    deletion touches the lines on each side of it."""
    lines: set[int] = set()
    for match in HUNK.finditer(diff):
        start, count = int(match.group(1)), int(match.group(2) or "1")
        lines.update(range(start, start + count) if count else (start, start + 1))
    return lines


def def_lines(source: str) -> dict[str, int]:
    """Each mutable function's mutmut stem (`x_f`, `xǁCǁm`) and the line of its `def`."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found[f"x_{node.name}"] = node.lineno
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    found[f"xǁ{node.name}ǁ{item.name}"] = item.lineno
    return found


def from_def(lines: list[str]) -> list[str]:
    """A copy's lines from its `def` on (spans start at the blank lines before it)."""
    start = next((i for i, line in enumerate(lines) if line.lstrip().startswith(("def ", "async def "))), 0)
    return lines[start:]


def mutated_line(orig: list[str], mutant: list[str], def_line: int) -> int | None:
    """The source line a mutant changes, from its copy against the original's;
    None when the copies don't line up (it then counts as changed)."""
    orig, mutant = from_def(orig), from_def(mutant)
    if len(orig) != len(mutant):
        return None
    offset = next((i for i, (a, b) in enumerate(zip(orig, mutant, strict=True)) if i and a != b), None)
    return None if offset is None else def_line + offset


def mutant_names() -> set[str]:
    """Every mutant mutmut generated, from the .spans files under mutants/."""
    names = set()
    for spans_file in MUTANTS.joinpath(SOURCE).rglob("*.py.spans"):
        module = str(spans_file.relative_to(MUTANTS / "src")).removesuffix(".py.spans").replace("/", ".")
        spans = json.loads(spans_file.read_text(encoding="utf-8"))["spans"]
        names.update(f"{module}.{name}" for name in spans if not name.endswith("__mutmut_orig"))
    return names


def selected(base: str) -> list[str]:
    """The mutants on lines changed since the merge base with `base`, read
    from mutants/. A changed file with functions but no spans stops it: its
    mutants weren't generated, and passing would test nothing."""
    since = git("merge-base", base, "HEAD").strip()
    chosen = []
    for path in git("diff", "--name-only", "--diff-filter=AMR", since, "--", SOURCE).split():
        if not path.endswith(".py") or path.startswith(TESTS):
            continue
        touched = changed_lines(git("diff", "-U0", "--no-color", since, "--", path))
        defs = def_lines(Path(path).read_text(encoding="utf-8"))
        if not touched or not defs:
            continue
        spans_file = MUTANTS / f"{path}.spans"
        if not spans_file.is_file():
            raise SystemExit(f"mutants: {path} changed but mutmut generated no mutants for it ({spans_file} missing)")
        copy = (MUTANTS / path).read_text(encoding="utf-8").splitlines()
        spans: dict[str, list[int]] = json.loads(spans_file.read_text(encoding="utf-8"))["spans"]

        def lines(name: str, copy: list[str] = copy, spans: dict[str, list[int]] = spans) -> list[str]:
            first, last = spans[name]
            return copy[first - 1 : last]

        module = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
        for name in spans:
            variant = VARIANT.match(name)
            if variant is None or variant["n"] == "orig" or variant["stem"] not in defs:
                continue
            orig = f"{variant['stem']}__mutmut_orig"
            line = mutated_line(lines(orig), lines(name), defs[variant["stem"]]) if orig in spans else None
            if line is None or line in touched:
                chosen.append(f"{module}.{name}")
    return chosen


def parse_baseline(text: str) -> dict[str, str]:
    """BASELINE's entries: `<mutant id> <reason>` per line; `#` lines and
    blank lines skipped. A missing reason or an id listed twice is an error."""
    entries: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, _, reason = line.strip().partition(" ")
        if not reason.strip():
            raise SystemExit(f"mutants: {BASELINE}:{number}: {name} has no reason")
        if name in entries:
            raise SystemExit(f"mutants: {BASELINE}:{number}: {name} is listed twice")
        entries[name] = reason.strip()
    return entries


def judge(
    chosen: set[str],
    statuses: dict[str, str],
    baseline: dict[str, str],
    base_baseline: set[str] | None,
    existing: set[str],
) -> list[str]:
    """What fails the gate: a chosen mutant with no status (mutmut didn't
    test it); one missed that the baseline doesn't list; a listed one now
    caught (remove it: the baseline only shrinks); a listed one that no
    longer exists; and an entry the base's baseline lacks (`base_baseline`
    None: the base has none yet, so every entry is new and allowed)."""
    problems = [f"no result for {name}" for name in sorted(chosen - statuses.keys())]
    for name in sorted(chosen & statuses.keys()):
        status = statuses[name]
        if status not in CAUGHT and name not in baseline:
            problems.append(f"{status}: {name}")
        elif status in CAUGHT and name in baseline:
            problems.append(f"caught now, remove it from {BASELINE}: {name}")
    problems += [f"{BASELINE} names a mutant that doesn't exist: {name}" for name in sorted(baseline.keys() - existing)]
    if base_baseline is not None:
        problems += [f"{BASELINE} gained an entry: {name}" for name in sorted(baseline.keys() - base_baseline)]
    return problems


def results() -> dict[str, str]:
    out = subprocess.run(("mutmut", "results", "--all", "true"), capture_output=True, text=True, check=False).stdout
    return {m.group(1): m.group(2) for m in map(RESULT.match, out.splitlines()) if m}


def base_entries(base: str) -> set[str] | None:
    """The baseline's entries at the merge base with `base`; None when it had no baseline."""
    since = git("merge-base", base, "HEAD").strip()
    shown = subprocess.run(("git", "show", f"{since}:{BASELINE}"), capture_output=True, text=True, check=False)
    return set(parse_baseline(shown.stdout)) if shown.returncode == 0 else None


def main(argv: list[str]) -> int:
    full = argv[:1] == ["--full"]
    if full:
        base, rest = "origin/main", argv[1:]
    else:
        base, rest = (argv[0], argv[1:]) if argv and not argv[0].startswith("-") else ("origin/main", argv)
    generated = subprocess.run(("mutmut", "run", *rest, GENERATE_ONLY), capture_output=True, text=True, check=False)
    if "nothing matches" not in generated.stdout + generated.stderr:
        print((generated.stdout + generated.stderr)[-3000:])
        print("mutants: generating the mutants failed")
        return 1
    existing = mutant_names()
    chosen = sorted(existing) if full else selected(base)
    print(f"mutants: {len(chosen)} mutants {'in total' if full else f'on lines changed since {base}'}")
    if chosen:
        done = subprocess.run(("mutmut", "run", *rest, *chosen), capture_output=True, text=True, check=False)
        if done.returncode:
            print((done.stdout + done.stderr)[-3000:])
            return 1
    baseline = parse_baseline(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else {}
    statuses = results()
    problems = judge(set(chosen), statuses, baseline, None if full else base_entries(base), existing)
    for problem in problems:
        print(problem)
    tested = [name for name in chosen if name in statuses]
    caught = sum(statuses[name] in CAUGHT for name in tested)
    listed = sum(name in baseline for name in tested if statuses[name] not in CAUGHT)
    print(
        f"mutants: {len(tested)} tested, {caught} caught, {listed} missed and in the baseline, "
        f"{len(problems)} problems (`mutmut show <name>` shows a mutant)"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
