"""Mutation testing with mutmut: `just mutants [base]` and `just mutants-full`.

With a BASE (default origin/main), only the functions and methods whose lines
the branch changed since its merge base with BASE are mutated, working-tree
changes included; with --full, all of src/merge_train (the tests excepted,
pyproject.toml's [tool.mutmut]). Further arguments go to `mutmut run`
(`--max-children 4`).

mutmut names a function's mutants `<module>.x_<function>__mutmut_<n>` and a
method's `<module>.xǁ<Class>ǁ<method>__mutmut_<n>`; nested functions are
mutated with the function around them, and module-level code isn't mutated.
Every selected mutant must be killed (or time out, which is a kill): one that
survives, or that no test reaches, is a behavior no test asserts. A mutant no
behavior can tell apart is excluded with `# pragma: no mutate` on its line and
a comment saying why.

Exit 0 when every selected mutant was caught, 1 otherwise, 2 on bad arguments.
"""

from __future__ import annotations

import ast
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

SOURCE = "src/merge_train/"
TESTS = "src/merge_train/tests/"
CAUGHT = {"killed", "timeout"}
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
RESULT = re.compile(r"^\s+(\S+): (.+)$")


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


def functions(source: str) -> list[tuple[str, int, int]]:
    """Each mutable function's mutmut name stem (`x_f`, `xǁCǁm`) and its line
    span, decorators included."""
    found = []

    def span(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int]:
        first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        return first, node.end_lineno or node.lineno

    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found.append((f"x_{node.name}", *span(node)))
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    found.append((f"xǁ{node.name}ǁ{item.name}", *span(item)))
    return found


def module_name(path: str) -> str:
    return path.removeprefix("src/").removesuffix(".py").replace("/", ".")


def patterns(base: str) -> list[str]:
    """mutmut name patterns for the functions changed since the merge base with `base`."""
    since = git("merge-base", base, "HEAD").strip()
    found = []
    paths = git("diff", "--name-only", "--diff-filter=AMR", since, "--", SOURCE).split()
    for path in paths:
        if not path.endswith(".py") or path.startswith(TESTS):
            continue
        touched = changed_lines(git("diff", "-U0", "--no-color", since, "--", path))
        for stem, first, last in functions(Path(path).read_text(encoding="utf-8")):
            if touched & set(range(first, last + 1)):
                found.append(f"{module_name(path)}.{stem}__mutmut_*")
    return found


def results() -> dict[str, str]:
    out = subprocess.run(("mutmut", "results", "--all", "true"), capture_output=True, text=True, check=False).stdout
    return {m.group(1): m.group(2) for m in map(RESULT.match, out.splitlines()) if m}


def main(argv: list[str]) -> int:
    full = argv[:1] == ["--full"]
    if full:
        base, rest, chosen = "", argv[1:], []
    else:
        base, rest = (argv[0], argv[1:]) if argv and not argv[0].startswith("-") else ("origin/main", argv)
        chosen = patterns(base)
        if not chosen:
            print(f"mutants: no function in {SOURCE} changed since {base}")
            return 0
        print(f"mutants: {len(chosen)} changed functions since {base}")
    done = subprocess.run(("mutmut", "run", *rest, *chosen), capture_output=True, text=True, check=False)
    if done.returncode:
        if "nothing matches" in done.stdout + done.stderr:
            print("mutants: the changed functions have no mutants")
            return 0
        print((done.stdout + done.stderr)[-3000:])
        return 1
    statuses = {
        name: status
        for name, status in results().items()
        if full or any(fnmatch.fnmatchcase(name, pattern) for pattern in chosen)
    }
    missed = sorted((name, status) for name, status in statuses.items() if status not in CAUGHT)
    for name, status in missed:
        print(f"{status}: {name}")
    caught = len(statuses) - len(missed)
    print(f"mutants: {len(statuses)} tested, {caught} caught, {len(missed)} missed (`mutmut show <name>` shows one)")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
