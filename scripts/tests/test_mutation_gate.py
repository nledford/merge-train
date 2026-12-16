"""The mutation gate's verdict (scripts/mutation_gate.py): what passes and what fails it."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mutation_gate as mutants

A, B, C = "m.x_f__mutmut_1", "m.x_f__mutmut_2", "m.x_g__mutmut_1"


def test_every_chosen_mutant_caught_passes() -> None:
    assert mutants.judge({A, B}, {A: "killed", B: "timeout"}, {}, set(), {A, B}) == []


def test_a_chosen_mutant_with_no_result_fails() -> None:
    assert mutants.judge({A, B}, {A: "killed"}, {}, set(), {A, B}) == [f"no result for {B}"]


def test_a_missed_mutant_fails_unless_the_baseline_lists_it() -> None:
    statuses = {A: "survived", B: "no tests"}
    assert mutants.judge({A, B}, statuses, {}, set(), {A, B}) == [f"survived: {A}", f"no tests: {B}"]
    assert mutants.judge({A, B}, statuses, {A: "r", B: "r"}, {A, B}, {A, B}) == []


def test_a_listed_mutant_now_caught_asks_for_its_removal() -> None:
    assert mutants.judge({A}, {A: "killed"}, {A: "r"}, {A}, {A}) == [
        f"caught now, remove it from mutants-baseline.txt: {A}"
    ]


def test_an_entry_for_a_mutant_that_no_longer_exists_fails() -> None:
    assert mutants.judge(set(), {}, {C: "r"}, {C}, {A}) == [
        f"mutants-baseline.txt names a mutant that doesn't exist: {C}"
    ]


def test_the_baseline_may_not_gain_an_entry_once_the_base_has_one() -> None:
    assert mutants.judge({A}, {A: "survived"}, {A: "r"}, set(), {A}) == [f"mutants-baseline.txt gained an entry: {A}"]
    assert mutants.judge({A}, {A: "survived"}, {A: "r"}, None, {A}) == []


def test_baseline_entries_need_a_reason_and_appear_once() -> None:
    assert mutants.parse_baseline(f"# why\n\n{A} no test drives it yet (#3)\n") == {A: "no test drives it yet (#3)"}
    with pytest.raises(SystemExit, match="has no reason"):
        mutants.parse_baseline(f"{A}\n")
    with pytest.raises(SystemExit, match="listed twice"):
        mutants.parse_baseline(f"{A} r\n{A} r\n")


def test_a_mutants_line_comes_from_its_copy_against_the_original() -> None:
    orig = ["", "def f(x):", "    y = 1", "    return x + y"]
    mutant = ["", "def f(x):", "    y = 1", "    return x - y"]
    assert mutants.mutated_line(orig, mutant, 10) == 12
    assert mutants.mutated_line(orig, [*mutant, "    pass"], 10) is None


def test_changed_lines_cover_additions_and_both_sides_of_a_deletion() -> None:
    diff = "@@ -1,0 +2,3 @@\n+a\n@@ -9,2 +11,0 @@\n-b\n"
    assert mutants.changed_lines(diff) == {2, 3, 4, 11, 12}
