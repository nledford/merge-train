"""The mutation gate's verdict (scripts/mutation_gate.py): what passes and what fails it."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mutation_gate as mutants

A, B, C = "m.x_f__mutmut_1", "m.x_f__mutmut_2", "m.x_g__mutmut_1"
FA, FB, FC = "aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"
CURRENT = {FA: A, FB: B}


def entry(name: str, fingerprint: str) -> mutants.Entry:
    return mutants.Entry(name, fingerprint, "survived: r; #1")


def judge(chosen, statuses, baseline, base, current=CURRENT) -> list[str]:
    return mutants.judge(chosen, statuses, baseline, base, current, set()).problems


def prints(module: str, copy: list[str], spans: dict[str, list[int]]) -> dict[str, str]:
    return mutants.module_fingerprints(module, copy, spans)[0]


def copy_of(*functions: tuple[str, list[str]]) -> tuple[list[str], dict[str, list[int]]]:
    """A module's mutants/ copy: each (name, body) a function, with its span."""
    copy: list[str] = []
    spans = {}
    for name, body in functions:
        start = len(copy) + 1
        copy += ["", f"def {name}(x):", *body]
        spans[name] = [start, len(copy)]
    return copy, spans


def test_every_chosen_mutant_caught_passes() -> None:
    assert judge({A, B}, {A: "killed", B: "timeout"}, [], set()) == []


def test_a_chosen_mutant_with_no_result_fails() -> None:
    assert judge({A, B}, {A: "killed"}, [], set()) == [f"no result for {B}"]


def test_a_missed_mutant_fails_unless_the_baseline_lists_it() -> None:
    statuses = {A: "survived", B: "no tests"}
    assert judge({A, B}, statuses, [], set()) == [f"survived: {A}", f"no tests: {B}"]
    assert judge({A, B}, statuses, [entry(A, FA), entry(B, FB)], {FA, FB}) == []


def test_a_listed_mutant_now_caught_asks_for_its_removal() -> None:
    assert judge({A}, {A: "killed"}, [entry(A, FA)], {FA}) == [f"caught now, remove it from mutants-baseline.txt: {A}"]


def test_an_entry_whose_fingerprint_matches_no_mutant_fails() -> None:
    assert judge(set(), {}, [entry(A, FC)], {FC}) == [
        f"mutants-baseline.txt names a mutant that doesn't exist: {A} [{FC}]"
    ]


def test_an_entry_renumbered_counts_as_its_fingerprints_mutant() -> None:
    # The entry still says mutant 1, but its mutation is mutant 2 now.
    verdict = mutants.judge({A, B}, {A: "survived", B: "survived"}, [entry(A, FB)], {FB}, CURRENT, set())
    assert verdict.problems == [f"survived: {A}"]
    assert verdict.renamed == [f"renamed: {A} [{FB}] is {B} now"]
    assert verdict.listed == {B}
    caught = mutants.judge({B}, {B: "killed"}, [entry(A, FB)], {FB}, CURRENT, set())
    assert caught.problems == [f"caught now, remove it from mutants-baseline.txt: {B}"]


def test_the_baseline_may_not_gain_an_entry_once_the_base_has_one() -> None:
    assert judge({A}, {A: "survived"}, [entry(A, FA)], set()) == [f"mutants-baseline.txt gained an entry: {A} [{FA}]"]
    assert judge({A}, {A: "survived"}, [entry(A, FA)], None) == []


def test_a_gained_entry_is_found_by_fingerprint_not_by_name() -> None:
    # Same name as the base's entry, another mutation: gained.
    assert judge({B}, {B: "survived"}, [entry(A, FB)], {FA}) == [f"mutants-baseline.txt gained an entry: {A} [{FB}]"]
    # Another name, the base's mutation: not gained.
    assert judge({A}, {A: "survived"}, [entry(B, FA)], {FA}) == []


def test_baseline_entries_carry_a_fingerprint_a_reason_and_appear_once() -> None:
    assert mutants.parse_baseline(f"# why\n\n{A} [{FA}] no tests: none drives it yet (#3)\n") == [
        mutants.Entry(A, FA, "no tests: none drives it yet (#3)")
    ]
    with pytest.raises(SystemExit, match="has no reason"):
        mutants.parse_baseline(f"{A} [{FA}]\n")
    with pytest.raises(SystemExit, match="has no fingerprint"):
        mutants.parse_baseline(f"{A} survived: r\n")
    with pytest.raises(SystemExit, match="listed twice"):
        mutants.parse_baseline(f"{A} [{FA}] r\n{A} [{FB}] r\n")
    with pytest.raises(SystemExit, match="fingerprint .* is listed twice"):
        mutants.parse_baseline(f"{A} [{FA}] r\n{B} [{FA}] r\n")
    assert mutants.parse_baseline(f"{A} survived: r\n", legacy=True) == [mutants.Entry(A, None, "survived: r")]


def test_a_fingerprint_survives_renumbering_and_an_edit_elsewhere() -> None:
    body = ["    y = 1", "    return x + y"]
    before, before_spans = copy_of(
        ("x_f__mutmut_orig", body),
        ("x_f__mutmut_1", ["    y = 2", "    return x + y"]),
        ("x_f__mutmut_2", ["    y = 1", "    return x - y"]),
    )
    # A line added at the top renumbers them: y's mutant is 2 now.
    after, after_spans = copy_of(
        ("x_f__mutmut_orig", ["    x = abs(x)", *body]),
        ("x_f__mutmut_1", ["    x = abs(None)", *body]),
        ("x_f__mutmut_2", ["    x = abs(x)", "    y = 2", "    return x + y"]),
        ("x_f__mutmut_3", ["    x = abs(x)", "    y = 1", "    return x - y"]),
    )
    old = prints("m", before, before_spans)
    new = prints("m", after, after_spans)
    assert new["x_f__mutmut_2"] == old["x_f__mutmut_1"]
    assert new["x_f__mutmut_3"] == old["x_f__mutmut_2"]
    assert new["x_f__mutmut_1"] not in old.values()


def test_another_mutation_under_the_same_number_gets_another_fingerprint() -> None:
    first = copy_of(("x_f__mutmut_orig", ["    return x + 1"]), ("x_f__mutmut_1", ["    return x - 1"]))
    second = copy_of(("x_f__mutmut_orig", ["    return x + 1"]), ("x_f__mutmut_1", ["    return x + 2"]))
    assert prints("m", *first) != prints("m", *second)
    # The same mutation in another function or module is another mutant.
    other = copy_of(("x_g__mutmut_orig", ["    return x + 1"]), ("x_g__mutmut_1", ["    return x - 1"]))
    assert prints("m", *other)["x_g__mutmut_1"] != prints("m", *first)["x_f__mutmut_1"]
    assert prints("n", *first) != prints("m", *first)


def gate(before: list[str], after: list[str], listed: str, chosen: set[str]) -> mutants.Verdict:
    """The verdict when the baseline lists mutant `listed` of x_f (its body
    `before`, one `x = None` mutated to `x = ''` per mutant), the branch
    changes the body to `after`, and the `chosen` mutants survive."""

    def module(body: list[str]) -> tuple[list[str], dict[str, list[int]]]:
        twins = [i for i, line in enumerate(body) if line == "    x = None"]
        mutated = [[*body[:i], "    x = ''", *body[i + 1 :]] for i in twins]
        return copy_of(("x_f__mutmut_orig", body), *((f"x_f__mutmut_{n}", m) for n, m in enumerate(mutated, 1)))

    fingerprint = prints("m", *module(before))[listed]
    found, ambiguous = mutants.module_fingerprints("m", *module(after))
    current = {fp: f"m.{name}" for name, fp in found.items()}
    baseline = [entry(f"m.{listed}", fingerprint)]
    statuses = dict.fromkeys(chosen, "survived")
    return mutants.judge(chosen, statuses, baseline, {fingerprint}, current, {f"m.{name}" for name in ambiguous})


def test_a_line_copied_above_a_listed_survivor_does_not_inherit_its_entry() -> None:
    before = ["    y = 1", "    x = None", "    return x"]
    # The copy is mutant 1 now, on a changed line; the survivor, mutant 2, isn't.
    after = ["    y = 1", "    x = None", "    x = None", "    return x"]
    verdict = gate(before, after, "x_f__mutmut_1", {"m.x_f__mutmut_1"})
    assert "survived: m.x_f__mutmut_1" in verdict.problems
    assert "m.x_f__mutmut_1" not in verdict.listed


def test_an_entry_for_an_ambiguous_mutant_excuses_no_changed_lines_mutant() -> None:
    block = ["    y = 1", "    x = None", "    z = 2"]
    # Two identical blocks already: their mutants differ only by occurrence.
    # A third copied on top takes occurrence 0, the entry's.
    verdict = gate([*block, *block], [*block, *block, *block], "x_f__mutmut_1", {"m.x_f__mutmut_1"})
    assert verdict.listed == set()
    survived, ambiguous = verdict.problems
    assert survived == "survived: m.x_f__mutmut_1"
    assert ambiguous.startswith("mutants-baseline.txt entry m.x_f__mutmut_1 [")
    assert ambiguous.endswith(
        "is ambiguous: another mutant in its function makes the same change between the "
        "same lines, so it excuses no changed line's mutant (m.x_f__mutmut_1)"
    )
    # Off the changed lines, the entry still excuses its mutant.
    assert gate([*block, *block], [*block, *block], "x_f__mutmut_1", set()).problems == []


def test_only_a_repeated_change_in_the_same_place_is_ambiguous() -> None:
    copy, spans = copy_of(
        (
            "x_f__mutmut_orig",
            ["    a()", "    x = None", "    b()", "    x = None", "    a()", "    x = None", "    b()"],
        ),
        ("x_f__mutmut_1", ["    a()", "    x = ''", "    b()", "    x = None", "    a()", "    x = None", "    b()"]),
        ("x_f__mutmut_2", ["    a()", "    x = None", "    b()", "    x = ''", "    a()", "    x = None", "    b()"]),
        ("x_f__mutmut_3", ["    a()", "    x = None", "    b()", "    x = None", "    a()", "    x = ''", "    b()"]),
    )
    found, ambiguous = mutants.module_fingerprints("m", copy, spans)
    assert len(set(found.values())) == 3
    assert ambiguous == {"x_f__mutmut_1", "x_f__mutmut_3"}


def test_identical_mutations_in_one_function_get_their_own_fingerprints() -> None:
    copy, spans = copy_of(
        ("x_f__mutmut_orig", ["    x = None", "    x = None"]),
        ("x_f__mutmut_1", ["    x = ''", "    x = None"]),
        ("x_f__mutmut_2", ["    x = None", "    x = ''"]),
    )
    found = prints("m", copy, spans)
    assert found["x_f__mutmut_1"] != found["x_f__mutmut_2"]


def test_fingerprinting_the_baseline_keeps_its_comments_order_and_reasons() -> None:
    text = f"# why\n{B} survived: b; #2\n{A} no tests: a; #1\n{C} survived: c; #3\n"
    new, unmatched = mutants.add_fingerprints(text, {A: FA, B: FB})
    assert new == f"# why\n{B} [{FB}] survived: b; #2\n{A} [{FA}] no tests: a; #1\n{C} survived: c; #3\n"
    assert unmatched == [C]


def test_rekeying_the_baseline_renames_entries_by_fingerprint() -> None:
    text = f"# why\n{A} [{FB}] survived: b; #2\n{C} [{FC}] survived: c; #3\n"
    new, renamed, unmatched = mutants.rekey(text, CURRENT)
    assert new == f"# why\n{B} [{FB}] survived: b; #2\n{C} [{FC}] survived: c; #3\n"
    assert renamed == [f"{A} -> {B}"]
    assert unmatched == [C]


def test_a_mutants_line_comes_from_its_copy_against_the_original() -> None:
    orig = ["", "def f(x):", "    y = 1", "    return x + y"]
    mutant = ["", "def f(x):", "    y = 1", "    return x - y"]
    assert mutants.mutated_line(orig, mutant, 10) == 12
    assert mutants.mutated_line(orig, orig, 10) is None


def test_a_mutant_that_drops_a_line_comes_from_the_line_it_drops() -> None:
    """Removing an argument from a call written one per line shortens the
    copy: the mutant still belongs to that line, not to every changed line."""
    orig = ["def f(x):", "    run(", "        x,", "        check=True,", "    )"]
    assert mutants.mutated_line(orig, [orig[0], orig[1], orig[2], orig[4]], 10) == 13
    assert mutants.mutated_line(orig, [*orig, "    pass"], 10) == 15


def test_changed_lines_cover_additions_and_both_sides_of_a_deletion() -> None:
    diff = "@@ -1,0 +2,3 @@\n+a\n@@ -9,2 +11,0 @@\n-b\n"
    assert mutants.changed_lines(diff) == {2, 3, 4, 11, 12}
