"""Mutation testing with mutmut: `just mutants [base]`, `just mutants-full`
and `just mutants-baseline`.

With a BASE (default origin/main), only the mutants on lines the branch
changed since its merge base with BASE are tested, working-tree changes
included, as cargo-mutants' `--in-diff` does; with --full, every mutant in
src/merge_train (the tests excepted, pyproject.toml's [tool.mutmut]); with
--baseline, every mutant mutants-baseline.txt lists, so a listed one that a
test catches now, or that no longer exists, fails over the whole package and
not only on changed lines. Further arguments go to `mutmut run`
(`--max-children 4`).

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

mutmut numbers a function's mutants by position, so an edit to a function
renumbers them, and a name in the baseline can come to mean another mutation.
Each baseline entry is therefore `<mutant name> [<fingerprint>] <reason>`:
the fingerprint, twelve hex digits, is a hash of the mutant's module, its
function (`x_f`, `xǁCǁm`, without the number), and the original's changed
lines and the mutant's, each stripped of indentation. When another mutant in
the function makes the same change, the hash takes in the nearest non-blank
lines above and below it too, and, when those match as well, an occurrence
count in mutmut's order. A unique mutation's fingerprint so survives edits
around it, while a line copied to make a twin of a listed survivor changes
the survivor's fingerprint, and its entry fails as missing instead of
excusing the copy. A mutant whose change and surrounding lines another
mutant in its function repeats is ambiguous: on a pull request, an entry
that resolves to one never excuses it and fails, since the occurrence count
can't tell an old survivor from a new copy.

The gate matches entries to mutants by fingerprint: an entry whose name is
now another mutant's prints `renamed` and counts as that mutant, and one
whose fingerprint matches no mutant fails. The name is for people; `--rekey`
rewrites the names to the current ones. A gained entry is one whose
fingerprint the base's baseline lacks; an entry the base lists without a
fingerprint (the format before fingerprints) gets its name's fingerprint
from mutants generated at the merge base.

`--fingerprint-baseline [REV]` sets the baseline's fingerprints from the
mutants of git revision REV (the working tree without one), where its names
are valid; `--rekey` rewrites its names to the working tree's mutants. Both
generate the mutants in a throwaway copy, without running a test, and keep
every entry's order, status and reason; an entry they can't match is left as it is
and printed.

Exit 0 when every selected mutant was caught, 1 otherwise, 2 on bad arguments.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

SOURCE = "src/merge_train/"
TESTS = "src/merge_train/tests/"
MUTANTS = Path("mutants")
BASELINE = Path("mutants-baseline.txt")
CAUGHT = {"killed", "timeout"}
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
RESULT = re.compile(r"^\s+(\S+): (.+)$")
VARIANT = re.compile(r"^(?P<stem>.+)__mutmut_(?P<n>\d+|orig)$")
FINGERPRINT = re.compile(r"^\[([0-9a-f]{12})\]$")
# A name no function has: `mutmut run` with it generates every mutant, then
# stops on "nothing matches" without testing any.
GENERATE_ONLY = "merge_train.x_mutants_generate_only__mutmut_1"
# mutmut's own generation steps (the start of `mutmut run`), run in a
# throwaway copy: they write its mutants/ without collecting stats or running
# a test, which `mutmut run` does before it can stop.
GENERATE = (
    "import os\n"
    "from mutmut.__main__ import copy_src_dir, create_mutants, store_lines_covered_by_tests\n"
    "copy_src_dir()\n"
    "store_lines_covered_by_tests()\n"
    "create_mutants(os.cpu_count() or 1)\n"
)


@dataclass(frozen=True)
class Entry:
    """A baseline line: the mutant's name when it was listed, its fingerprint
    (None in the format before fingerprints) and the reason it is listed."""

    name: str
    fingerprint: str | None
    reason: str

    def line(self) -> str:
        return f"{self.name} [{self.fingerprint}] {self.reason}" if self.fingerprint else f"{self.name} {self.reason}"


@dataclass
class Verdict:
    """What fails the gate, which entries now name another mutant, and the
    current names of the mutants the baseline lists."""

    problems: list[str]
    renamed: list[str]
    listed: set[str]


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
    """The source line a mutant changes, from its copy against the original's:
    the first line after the `def` where they differ (a mutant that drops a
    line belongs to the line it drops); None when no line differs (it then
    counts as changed)."""
    orig, mutant = from_def(orig), from_def(mutant)
    offset = next((i for i, (a, b) in enumerate(zip(orig, mutant)) if i and a != b), None)
    if offset is None and len(orig) != len(mutant):
        offset = min(len(orig), len(mutant))
    return None if offset is None else def_line + offset


@dataclass(frozen=True)
class Change:
    """What a mutant changes: the original's lines and the mutant's, each
    stripped and joined, and the nearest non-blank unchanged lines above and
    below them in the original ("" at the function's end)."""

    before: str
    after: str
    above: str
    below: str


def change(orig: list[str], mutant: list[str]) -> Change:
    """What a mutant's copy changes against the original's: the lines left
    once the lines both share at the start and at the end are dropped, and
    the nearest non-blank shared ones around them. The copies' own names must
    be the same."""
    same = 0
    while same < min(len(orig), len(mutant)) and orig[same] == mutant[same]:
        same += 1
    tail = 0
    while tail < min(len(orig), len(mutant)) - same and orig[-1 - tail] == mutant[-1 - tail]:
        tail += 1
    return Change(
        "\n".join(line.strip() for line in orig[same : len(orig) - tail]),
        "\n".join(line.strip() for line in mutant[same : len(mutant) - tail]),
        next((line.strip() for line in reversed(orig[:same]) if line.strip()), ""),
        next((line.strip() for line in orig[len(orig) - tail :] if line.strip()), ""),
    )


@dataclass
class Fingerprints:
    """Mutants' full names by fingerprint, and the names of those whose
    mutation, place included, another mutant in its function shares."""

    names: dict[str, str]
    ambiguous: set[str]


def module_fingerprints(module: str, copy: list[str], spans: dict[str, list[int]]) -> tuple[dict[str, str], set[str]]:
    """Each mutant's fingerprint in one module's mutants/ copy, by its name
    (`x_f__mutmut_3`), and the names of the ambiguous ones; a function with
    no original copy has none. A mutation unique in its function hashes the
    module, the function and the change; one another mutant there repeats
    hashes the lines around it too, and an occurrence count in mutmut's order
    when those match as well, which makes it ambiguous."""

    def lines(name: str, stem: str) -> list[str]:
        first, last = spans[name]
        return [line.replace(name, stem) for line in from_def(copy[first - 1 : last])]

    changes: dict[str, tuple[str, Change]] = {}
    variants = [(m["stem"], int(m["n"]), m.string) for m in map(VARIANT.match, spans) if m and m["n"] != "orig"]
    for stem, _, name in sorted(variants):
        orig = f"{stem}__mutmut_orig"
        if orig in spans:
            changes[name] = (stem, change(lines(orig, stem), lines(name, stem)))
    repeated = Counter((stem, c.before, c.after) for stem, c in changes.values())
    placed = Counter((stem, c) for stem, c in changes.values())
    found: dict[str, str] = {}
    seen: Counter[tuple[str, Change]] = Counter()
    for name, (stem, c) in changes.items():
        parts = [module, stem, c.before, c.after]
        if repeated[(stem, c.before, c.after)] > 1:
            parts += [c.above, c.below, str(seen[(stem, c)])]
            seen[(stem, c)] += 1
        found[name] = hashlib.sha256("\0".join(parts).encode()).hexdigest()[:12]
    return found, {name for name, key in changes.items() if placed[key] > 1}


def fingerprints(tree: Path = Path()) -> Fingerprints:
    """The mutants in `tree`'s mutants/, by fingerprint; a module whose
    source is gone from `tree` is stale and skipped."""
    found = Fingerprints({}, set())
    for spans_file in tree.joinpath(MUTANTS, SOURCE).rglob("*.py.spans"):
        path = spans_file.relative_to(tree / MUTANTS).with_suffix("")
        if not (tree / path).is_file():
            continue
        module = str(path.relative_to("src")).removesuffix(".py").replace("/", ".")
        spans = json.loads(spans_file.read_text(encoding="utf-8"))["spans"]
        copy = spans_file.with_suffix("").read_text(encoding="utf-8").splitlines()
        by_name, ambiguous = module_fingerprints(module, copy, spans)
        found.names.update((fp, f"{module}.{name}") for name, fp in by_name.items())
        found.ambiguous.update(f"{module}.{name}" for name in ambiguous)
    return found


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


def parse_entry(line: str) -> Entry:
    """One baseline line, `<mutant name> [<fingerprint>] <reason>` (the
    fingerprint absent in the format before fingerprints)."""
    name, _, rest = line.strip().partition(" ")
    token, _, after = rest.partition(" ")
    fingerprint = FINGERPRINT.match(token)
    if fingerprint:
        return Entry(name, fingerprint.group(1), after.strip())
    return Entry(name, None, rest.strip())


def entry_lines(text: str) -> list[tuple[int, Entry | None]]:
    """Each line's number and its entry; None for a `#` line or a blank one."""
    return [
        (number, None if not line.strip() or line.lstrip().startswith("#") else parse_entry(line))
        for number, line in enumerate(text.splitlines(), 1)
    ]


def parse_baseline(text: str, *, legacy: bool = False) -> list[Entry]:
    """BASELINE's entries in order. A missing reason, a name or a fingerprint
    listed twice, or (unless `legacy`, the format before fingerprints is
    accepted) a missing fingerprint is an error."""
    entries: list[Entry] = []
    names: set[str] = set()
    prints: set[str] = set()
    for number, entry in entry_lines(text):
        if entry is None:
            continue
        where = f"mutants: {BASELINE}:{number}: {entry.name}"
        if not entry.reason:
            raise SystemExit(f"{where} has no reason")
        if entry.fingerprint is None and not legacy:
            raise SystemExit(f"{where} has no fingerprint (`--fingerprint-baseline REV` adds them)")
        if entry.name in names:
            raise SystemExit(f"{where} is listed twice")
        if entry.fingerprint in prints:
            raise SystemExit(f"{where}: its fingerprint [{entry.fingerprint}] is listed twice")
        names.add(entry.name)
        if entry.fingerprint:
            prints.add(entry.fingerprint)
        entries.append(entry)
    return entries


def rewrite_baseline(text: str, rewrite: Callable[[Entry], Entry | None]) -> tuple[str, list[str]]:
    """`text` with each entry replaced by `rewrite`'s, other lines kept; an
    entry it returns None for stays as it is and its name is returned."""
    out, unmatched = [], []
    for (_, entry), line in zip(entry_lines(text), text.splitlines(), strict=True):
        new = rewrite(entry) if entry else None
        if entry and new is None:
            unmatched.append(entry.name)
        out.append(new.line() if new else line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), unmatched


def add_fingerprints(text: str, by_name: dict[str, str]) -> tuple[str, list[str]]:
    """`text` with each entry's fingerprint set from `by_name` (fingerprints by
    full mutant name); the names it has no fingerprint for."""

    def rewrite(entry: Entry) -> Entry | None:
        fp = by_name.get(entry.name)
        return Entry(entry.name, fp, entry.reason) if fp else None

    return rewrite_baseline(text, rewrite)


def rekey(text: str, current: dict[str, str]) -> tuple[str, list[str], list[str]]:
    """`text` with each entry's name set to its fingerprint's mutant in
    `current` (full names by fingerprint); the renamed entries, and the
    names whose fingerprint matches no mutant."""
    renamed = []

    def rewrite(entry: Entry) -> Entry | None:
        name = current.get(entry.fingerprint or "")
        if name is None:
            return None
        if name != entry.name:
            renamed.append(f"{entry.name} -> {name}")
        return Entry(name, entry.fingerprint, entry.reason)

    new, unmatched = rewrite_baseline(text, rewrite)
    return new, renamed, unmatched


def judge(
    chosen: set[str],
    statuses: dict[str, str],
    baseline: list[Entry],
    base_baseline: set[str] | None,
    current: dict[str, str],
    ambiguous: set[str],
) -> Verdict:
    """What fails the gate: a chosen mutant with no status (mutmut didn't
    test it); one missed that the baseline doesn't list; a listed one now
    caught (remove it: the baseline only shrinks); an entry whose fingerprint
    matches no mutant in `current` (full names by fingerprint); an entry
    that resolves to a chosen mutant in `ambiguous`, which it doesn't excuse;
    and an entry whose fingerprint the base's baseline lacks (`base_baseline`,
    its fingerprints; None: the base has none yet, so every entry is new and
    allowed). An entry counts as its fingerprint's mutant, renamed when that
    mutant's name is no longer the entry's."""
    problems = [f"no result for {name}" for name in sorted(chosen - statuses.keys())]
    listed: set[str] = set()
    renamed: list[str] = []
    missing: list[str] = []
    for entry in baseline:
        name = current.get(entry.fingerprint or "")
        if name is None:
            missing.append(f"{BASELINE} names a mutant that doesn't exist: {entry.name} [{entry.fingerprint}]")
            continue
        if name in chosen and name in ambiguous:
            missing.append(
                f"{BASELINE} entry {entry.name} [{entry.fingerprint}] is ambiguous: another mutant in its function "
                f"makes the same change between the same lines, so it excuses no changed line's mutant ({name})"
            )
            continue
        listed.add(name)
        if name != entry.name:
            renamed.append(f"renamed: {entry.name} [{entry.fingerprint}] is {name} now")
    for name in sorted(chosen & statuses.keys()):
        status = statuses[name]
        if status not in CAUGHT and name not in listed:
            problems.append(f"{status}: {name}")
        elif status in CAUGHT and name in listed:
            problems.append(f"caught now, remove it from {BASELINE}: {name}")
    problems += missing
    if base_baseline is not None:
        problems += [
            f"{BASELINE} gained an entry: {entry.name} [{entry.fingerprint}]"
            for entry in baseline
            if entry.fingerprint not in base_baseline
        ]
    return Verdict(problems, renamed, listed)


def results() -> dict[str, str]:
    out = subprocess.run(("mutmut", "results", "--all", "true"), capture_output=True, text=True, check=False).stdout
    return {m.group(1): m.group(2) for m in map(RESULT.match, out.splitlines()) if m}


def base_entries(base: str) -> set[str] | None:
    """The fingerprints of the baseline's entries at the merge base with
    `base`; None when it had no baseline. An entry listed without one (the
    format before fingerprints) gets its name's, from the mutants generated
    at the merge base; one whose name matches no mutant there excuses none."""
    since = git("merge-base", base, "HEAD").strip()
    shown = subprocess.run(("git", "show", f"{since}:{BASELINE}"), capture_output=True, text=True, check=False)
    if shown.returncode:
        return None
    entries = parse_baseline(shown.stdout, legacy=True)
    by_name = {}
    if any(entry.fingerprint is None for entry in entries):
        by_name = {name: fp for fp, name in generated(since).names.items()}
    return {fp for entry in entries if (fp := entry.fingerprint or by_name.get(entry.name))}


def export(rev: str | None, into: Path) -> None:
    """Writes git revision `rev`'s files into `into`, or, with None, the
    working tree's (tracked and untracked, ignored ones excepted)."""
    if rev is not None:
        archive = subprocess.run(("git", "archive", "--format=tar", rev), capture_output=True, check=False)
        if archive.returncode:
            raise SystemExit(f"mutants: `git archive {rev}` failed: {archive.stderr.decode(errors='replace')[-300:]}")
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(into, filter="data")
        return
    for name in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0"):
        if name and Path(name).is_file():
            (into / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(name, into / name)


def generated(rev: str | None) -> Fingerprints:
    """The mutants by fingerprint at git revision `rev` (None: the working
    tree), generated in a throwaway copy without running a test."""
    with tempfile.TemporaryDirectory(prefix="mutants-") as folder:
        tree = Path(folder)
        export(rev, tree)
        done = subprocess.run((sys.executable, "-c", GENERATE), cwd=tree, capture_output=True, text=True, check=False)
        if done.returncode:
            print((done.stdout + done.stderr)[-3000:])
            raise SystemExit(f"mutants: generating the mutants at {rev or 'the working tree'} failed")
        return fingerprints(tree)


def fingerprint_baseline(rev: str | None) -> int:
    """Sets every baseline entry's fingerprint from its name's mutant at `rev`
    (None: the working tree); prints the entries left ambiguous."""
    found = generated(rev)
    by_name = {name: fp for fp, name in found.names.items()}
    text, unmatched = add_fingerprints(BASELINE.read_text(encoding="utf-8"), by_name)
    BASELINE.write_text(text, encoding="utf-8")
    where = rev or "the working tree"
    for name in unmatched:
        print(f"mutants: no mutant {name} at {where}; its entry is unchanged")
    entries = parse_baseline(text, legacy=True)
    ambiguous = [entry.name for entry in entries if entry.name in found.ambiguous]
    for name in ambiguous:
        print(f"mutants: {name} is ambiguous: another mutant in its function makes the same change in the same place")
    print(
        f"mutants: {len(entries) - len(unmatched)} of {len(entries)} entries fingerprinted at {where}, "
        f"{len(unmatched)} unmatched, {len(ambiguous)} ambiguous"
    )
    return 1 if unmatched else 0


def rekey_baseline() -> int:
    """Sets every baseline entry's name to its fingerprint's mutant in the working tree."""
    text, renamed, unmatched = rekey(BASELINE.read_text(encoding="utf-8"), generated(None).names)
    BASELINE.write_text(text, encoding="utf-8")
    for line in renamed:
        print(f"renamed: {line}")
    for name in unmatched:
        print(f"mutants: {name}'s fingerprint matches no mutant; its entry is unchanged")
    print(f"mutants: {len(renamed)} entries renamed, {len(unmatched)} unmatched")
    return 1 if unmatched else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--fingerprint-baseline"]:
        if len(argv) > 2:
            print("usage: mutation_gate.py --fingerprint-baseline [REV]")
            return 2
        return fingerprint_baseline(argv[1] if len(argv) == 2 else None)
    if argv[:1] == ["--rekey"]:
        if len(argv) != 1:
            print("usage: mutation_gate.py --rekey")
            return 2
        return rekey_baseline()
    mode = argv[0] if argv[:1] in (["--full"], ["--baseline"]) else None
    if mode:
        base, rest = "origin/main", argv[1:]
    else:
        base, rest = (argv[0], argv[1:]) if argv and not argv[0].startswith("-") else ("origin/main", argv)
    generation = subprocess.run(("mutmut", "run", *rest, GENERATE_ONLY), capture_output=True, text=True, check=False)
    if "nothing matches" not in generation.stdout + generation.stderr:
        print((generation.stdout + generation.stderr)[-3000:])
        print("mutants: generating the mutants failed")
        return 1
    current = fingerprints()
    baseline = parse_baseline(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else []
    if mode == "--full":
        chosen, scope = sorted(mutant_names()), "in total"
    elif mode == "--baseline":
        listed = {current.names[entry.fingerprint] for entry in baseline if entry.fingerprint in current.names}
        chosen, scope = sorted(listed), f"listed in {BASELINE}"
    else:
        chosen, scope = selected(base), f"on lines changed since {base}"
    print(f"mutants: {len(chosen)} mutants {scope}")
    if chosen:
        done = subprocess.run(("mutmut", "run", *rest, *chosen), capture_output=True, text=True, check=False)
        if done.returncode:
            print((done.stdout + done.stderr)[-3000:])
            return 1
    statuses = results()
    # Only a pull request's changed lines can hold a new twin of a listed
    # survivor; --full and --baseline test both twins or only listed ones.
    verdict = judge(
        set(chosen),
        statuses,
        baseline,
        base_entries(base) if mode is None else None,
        current.names,
        current.ambiguous if mode is None else set(),
    )
    for line in verdict.renamed:
        print(line)
    if verdict.renamed:
        print("mutants: `just mutants-rekey` rewrites the renamed entries' names")
    for problem in verdict.problems:
        print(problem)
    tested = [name for name in chosen if name in statuses]
    caught = sum(statuses[name] in CAUGHT for name in tested)
    missed = sum(name in verdict.listed for name in tested if statuses[name] not in CAUGHT)
    print(
        f"mutants: {len(tested)} tested, {caught} caught, {missed} missed and in the baseline, "
        f"{len(verdict.problems)} problems (`mutmut show <name>` shows a mutant)"
    )
    return 1 if verdict.problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
