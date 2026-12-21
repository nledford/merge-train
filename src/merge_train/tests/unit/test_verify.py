"""Decision tests for verify.py: `uvx --with pytest pytest tests`."""

import unittest
from pathlib import Path
from typing import ClassVar

import pytest

from merge_train.verify import (
    golden_files,
    is_failure_line,
    judge_commits,
    minutes,
    number_clashes,
    parse_mutants,
    parse_pr_size,
    quick_ci_summary,
    red_first_greens,
    red_first_reds,
    scenario_summary,
    touches_rust,
    tracked_changes,
    ui_coverage,
    wants_red_first,
    worktree_env,
)


class Numbers(unittest.TestCase):
    MAIN: ClassVar = [
        "docs/design/decisions/209-hook-priority.md",
        "docs/design/decisions/README.md",
        "migrations/0015_leases.sql",
    ]

    def test_a_decision_number_main_has_under_another_name_clashes(self):
        clashes = number_clashes(["docs/design/decisions/209-maintenance-standing.md"], self.MAIN)
        self.assertEqual(len(clashes), 1)
        self.assertIn("209-hook-priority.md", clashes[0])

    def test_a_migration_number_clashes_whatever_its_padding(self):
        self.assertEqual(len(number_clashes(["migrations/015_claims.sql"], self.MAIN)), 1)

    def test_a_new_number_is_fine(self):
        self.assertEqual(number_clashes(["docs/design/decisions/211-x.md", "migrations/0016_y.sql"], self.MAIN), [])

    def test_the_same_file_already_on_main_is_not_a_clash(self):
        self.assertEqual(number_clashes(["docs/design/decisions/209-hook-priority.md"], self.MAIN), [])

    def test_a_decision_and_a_migration_with_one_number_dont_clash(self):
        self.assertEqual(number_clashes(["docs/design/decisions/15-x.md"], self.MAIN), [])


class UiCoverage(unittest.TestCase):
    def test_a_shared_component_refuses_a_name_subset_and_no_run(self):
        paths = ["crates/web/src/components/table.rs"]
        self.assertIsNotNone(ui_coverage(paths, "chromium:Table")[0])
        self.assertIsNotNone(ui_coverage(paths, None)[0])
        self.assertEqual(ui_coverage(paths, "chromium"), (None, None))

    def test_the_gallery_counts_as_shared(self):
        self.assertIsNotNone(ui_coverage(["crates/web/src/gallery.rs"], "chromium:x")[0])

    def test_another_web_change_without_a_ui_run_only_warns(self):
        self.assertEqual(ui_coverage(["crates/web/src/pages/log.rs"], None)[0], None)
        self.assertIsNotNone(ui_coverage(["crates/web/src/pages/log.rs"], None)[1])
        self.assertEqual(ui_coverage(["crates/web/src/pages/log.rs"], "chromium:Log"), (None, None))

    def test_no_web_change_says_nothing(self):
        self.assertEqual(ui_coverage(["crates/app/src/lib.rs"], None), (None, None))


class Golden(unittest.TestCase):
    def test_finds_golden_files(self):
        self.assertEqual(
            golden_files(["crates/adapters/config/tests/golden/v1.toml", "src/main.rs"]),
            ["crates/adapters/config/tests/golden/v1.toml"],
        )


class Minutes(unittest.TestCase):
    def test_seconds_under_a_minute_minutes_after(self):
        self.assertEqual(minutes(42.4), "42 s")
        self.assertEqual(minutes(450), "7.5 min")


class JudgeCommits(unittest.TestCase):
    ok = ("test: a refusal", "docs: decision 210", "feat: the refusal")

    def test_a_finished_branch_at_its_checkpoint_passes(self):
        self.assertEqual(judge_commits(self.ok, "feat: the refusal"), [])

    def test_no_checkpoint_named_only_checks_the_commits(self):
        self.assertEqual(judge_commits(self.ok, None), [])

    def test_a_commit_past_the_checkpoint_is_overreach(self):
        problems = judge_commits(self.ok, "docs: decision 210")
        self.assertEqual(len(problems), 1)
        self.assertIn("went past the checkpoint", problems[0])
        self.assertIn("feat: the refusal", problems[0])

    def test_a_checkpoint_not_reached_is_named(self):
        problems = judge_commits(self.ok[:2], "feat: the refusal")
        self.assertIn("isn't on the branch", problems[0])

    def test_wip_and_fixups_are_unfinished(self):
        for s in ("wip: half", "WIP: half", "fixup! feat: x", "squash! test: y", "amend! docs: z"):
            with self.subTest(s):
                self.assertIn("unfinished", judge_commits([s], None)[0])

    def test_an_unconventional_subject_is_named(self):
        self.assertIn("not a Conventional", judge_commits(["Fix the thing"], None)[0])

    def test_scopes_and_breaking_marks_are_conventional(self):
        self.assertEqual(judge_commits(["feat(web)!: x", "fix(api): y"], None), [])

    def test_an_empty_branch_fails(self):
        self.assertEqual(judge_commits([], None), ["no commits above the base"])


class Status(unittest.TestCase):
    def test_untracked_files_are_ignored_and_tracked_ones_kept(self):
        self.assertEqual(tracked_changes("?? scratch.txt\n M src/main.rs\nA  x.rs\n"), [" M src/main.rs", "A  x.rs"])

    def test_a_clean_status_has_none(self):
        self.assertEqual(tracked_changes(""), [])


class Size(unittest.TestCase):
    def test_the_count_is_the_one_pr_size_prints(self):
        out = (
            "pr-size: 712 changed production lines against origin/main (merge base abc123)\n"
            "pr-size: over 600, so the pull request's body says why the change can't be split (development.md §13.8)\n"
        )
        self.assertEqual(parse_pr_size(out), 712)

    def test_output_without_a_count_gives_none(self):
        self.assertIsNone(parse_pr_size('pr-size: no merge base between "x" and HEAD\n'))


class Choices(unittest.TestCase):
    def test_red_first_only_for_a_test_commit_first(self):
        self.assertTrue(wants_red_first(["test: x", "feat: y"]))
        self.assertFalse(wants_red_first(["docs: x"]))
        self.assertFalse(wants_red_first([]))

    def test_mutants_only_when_rust_changed(self):
        self.assertTrue(touches_rust(["docs/a.md", "crates/app/src/x.rs"]))
        self.assertTrue(touches_rust(["crates/app/Cargo.toml"]))
        self.assertFalse(touches_rust(["docs/a.md", "features/x.feature"]))


class MutantsSummary(unittest.TestCase):
    def test_a_clean_run(self):
        m = parse_mutants("noise\n17 mutants tested in 7m: 13 caught, 4 unviable\nmbx[cache]: …")
        self.assertTrue(m.ok())
        self.assertEqual((m.tested, m.caught, m.unviable), (17, 13, 4))

    def test_missed_and_timeouts_fail(self):
        m = parse_mutants("52 mutants tested in 9m: 2 missed, 30 caught, 19 unviable, 1 timeout")
        self.assertFalse(m.ok())
        self.assertEqual((m.missed, m.timeouts, m.caught), (2, 1, 30))

    def test_a_single_mutant_summary_is_read(self):
        m = parse_mutants("1 mutant tested in 2m: 1 caught\nmbx[cache]: …")
        self.assertTrue(m.ok())
        self.assertEqual((m.tested, m.caught), (1, 1))

    def test_a_crate_joining_the_gate_and_the_diff_are_summed(self):
        log = "42 mutants tested in 49s: 34 caught, 8 unviable\nmbx…\n1 mutant tested in 3s: 1 unviable"
        m = parse_mutants(log)
        self.assertEqual((m.tested, m.caught, m.unviable), (43, 34, 9))

    def test_a_miss_in_either_run_fails(self):
        log = "3 mutants tested in 1m: 1 missed, 2 caught\n3 mutants tested in 1m: 3 caught"
        self.assertFalse(parse_mutants(log).ok())

    def test_no_summary_is_not_a_pass(self):
        self.assertFalse(parse_mutants("error: build failed").ok())


class RedFirst(unittest.TestCase):
    log = (
        "red  crates/domain/src/lib.rs::tests::a\n"
        "red  features/x.feature::B (acceptance)\n"
        "GREEN crates/app/src/y.rs::tests::c: passed at the test: commit\n"
        "red-first: the whole check took 198.9 s\n"
    )

    def test_greens_are_quoted_exactly(self):
        self.assertEqual(
            red_first_greens(self.log), ["GREEN crates/app/src/y.rs::tests::c: passed at the test: commit"]
        )

    def test_reds_are_counted_without_its_timing_lines(self):
        self.assertEqual(red_first_reds(self.log), 2)


class FailureLines(unittest.TestCase):
    def test_a_passing_test_named_for_a_failure_is_not_quoted(self):
        self.assertFalse(is_failure_line("  ✔ a run whose every scenario failed is failed (0.5ms)"))

    def test_lint_and_test_failures_are_quoted(self):
        for line in (
            "error: recipe `lint` failed on line 218 with exit code 1",
            ".cargo/mutants.toml: exclude_re 'x' matches no mutant; the same mutant is now at y",
            "        FAIL [   0.016s] (1/1) app execution::tests::a",
            "GREEN crates/app/src/y.rs::tests::c",
        ):
            with self.subTest(line):
                self.assertTrue(is_failure_line(line))


class Summaries(unittest.TestCase):
    def test_scenarios_and_skip_list(self):
        log = "12 scenarios (12 passed)\n40 steps (40 passed)\nSkipped tests: none\n"
        self.assertEqual(scenario_summary(log), "12 scenarios (12 passed); Skipped tests: none")

    def test_quick_ci_takes_tests_and_scenarios(self):
        log = "Summary [  48.5s] 7434 tests run: 7434 passed, 0 skipped\n1465 scenarios (1465 passed)\n"
        self.assertEqual(
            quick_ci_summary(log),
            "Summary [  48.5s] 7434 tests run: 7434 passed, 0 skipped; 1465 scenarios (1465 passed)",
        )


class WorktreeEnv(unittest.TestCase):
    def test_a_target_inherited_from_another_worktree_is_replaced(self):
        env = worktree_env(Path("/r/.worktrees/q-a"), {"CARGO_TARGET_DIR": "/r/.worktrees/q-b/target", "PATH": "/bin"})
        self.assertEqual(env["CARGO_TARGET_DIR"], "/r/.worktrees/q-a/target")
        self.assertEqual(env["PATH"], "/bin")

    def test_no_inherited_target_still_gets_the_worktrees_own(self):
        self.assertEqual(worktree_env(Path("/r/.worktrees/q-a"), {})["CARGO_TARGET_DIR"], "/r/.worktrees/q-a/target")


def test_with_no_target_variable_a_worktree_keeps_the_inherited_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    from merge_train import verify

    monkeypatch.setattr(verify, "CONFIG", dataclasses.replace(verify.CONFIG, target_env=""))
    inherited = {"PATH": "/bin"}
    env = worktree_env(Path("/r/.worktrees/q-a"), inherited)
    assert env == {"PATH": "/bin"}
    assert env is not inherited


def test_a_recipe_waiting_for_a_busy_check_says_so_in_verifys_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import subprocess

    from merge_train import train, verify

    running = [train.BusyProcess(9, "just lint", train.ROOT)]
    monkeypatch.setattr(train, "BUSY", "just lint")
    monkeypatch.setattr(train, "busy_processes", lambda: list(running))
    monkeypatch.setattr(train, "lineage", set)
    monkeypatch.setattr(train.time, "sleep", lambda _: running.clear())
    monkeypatch.setattr(train, "say", lambda line: pytest.fail(f"said to the train's log: {line}"))
    monkeypatch.setattr(verify, "OUT", tmp_path)
    monkeypatch.setattr(verify.subprocess, "run", lambda args, **_: subprocess.CompletedProcess(args, 0))
    verify.recipe(verify.Run(tmp_path / "wt", "origin/main"), "lint", "lint")
    out = capsys.readouterr().out
    assert "verify: waiting for a busy check in this repository to end: just lint (pid 9) (" in out
