Feature: A check on main the merged pull request already passed on the same files
  main's CI runs again what the merged pull request's own CI ran. When that run
  passed a required check on exactly the files main now holds, with every step
  the configuration names, the next PR doesn't wait for it on main. A check
  that failed on main still stops the train, whenever the train reads it.

  Background:
    Given worktrees "a", "b" and "c" hold PRs #7, #8 and #9
    And main's macOS check gets no runner on the commit PR #7 merges as

  Scenario: The next PR goes on when the merged one proves the check
    When the train lands "a" and "b"
    Then PRs #7 and #8 landed with no wait
    And the train's log names the check, PR #7's run and the commit
    And a receipt records the check and PR #7's run

  Scenario: A check that passed with its steps skipped proves nothing
    Given PR #7's own macOS check passed with a step skipped
    And main's macOS check passes on PR #7's commit after 40 minutes
    When the train lands "a" and "b"
    Then PR #8 landed after at least 40 minutes

  Scenario: A pull request retargeted after its CI run proves nothing
    Given PR #7 was retargeted to main after its CI run
    And main's macOS check passes on PR #7's commit after 40 minutes
    When the train lands "a" and "b"
    Then PR #8 landed after at least 40 minutes

  Scenario: Only one commit is gone past
    Given main's macOS check gets no runner on the commit PR #8 merges as
    And main's macOS check passes on PR #7's commit after 40 minutes
    When the train lands "a", "b" and "c"
    Then PRs #7 and #8 landed with no wait
    And PR #9 landed after at least 40 minutes

  Scenario: A check the pull request passed more than a day before it merged proves nothing
    Given PR #7's own checks finished 25 hours before it merged
    And main's macOS check passes on PR #7's commit after 40 minutes
    When the train lands "a" and "b"
    Then PR #8 landed after at least 40 minutes

  Scenario: Main's run is canceled on a commit gone past
    Given PR #8's own checks take an hour
    And main's run on PR #7's commit is canceled after 20 minutes
    When the train lands "a" and "b"
    Then PR #8 is held because main's CI didn't pass on PR #7's commit
    And PR #8's auto-merge is off

  Scenario: Main goes red two commits back
    Given main's macOS check fails on PR #7's commit once PR #8 merges
    When the train lands "a", "b" and "c"
    Then PRs #7 and #8 landed with no wait
    And PR #9 is held because main's CI didn't pass on PR #7's commit

  Scenario: Main goes red while a PR is armed
    Given PR #8's own checks take an hour
    And main's macOS check fails on PR #7's commit after 20 minutes
    When the train lands "a" and "b"
    Then PR #8 is held because main's CI didn't pass on PR #7's commit
    And PR #8's auto-merge is off
