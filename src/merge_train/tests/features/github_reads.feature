Feature: A failed GitHub read is never an answer
  A gh call that fails, gives no answer in time or prints what can't be read
  says nothing about GitHub. The train reads again for a while, then stops,
  naming the read; only an answer GitHub gave decides. Before #70 a failed
  read of a branch's PR stopped the train as "no open PR", and a failed read
  of main's rules put the configured list of required checks in force for
  the rest of the run.

  Scenario: A failed read of a branch's PR is read again, and the answer decides
    Given PR #7 is open and ready
    And GitHub fails the first read of the branch's PRs
    When the train looks for the open PR of "feat/7"
    Then it finds PR #7
    And the train says "couldn't read the open PR for feat/7; retrying"

  Scenario: A read of a branch's PR that keeps failing stops the train, naming the read
    Given PR #7 is open and ready
    And GitHub fails every read of the branch's PRs
    When the train looks for the open PR of "feat/7"
    Then the train stops with "couldn't read the open PR for feat/7"

  Scenario: Only GitHub's answer says a branch has no open PR
    Given PR #7 is open and ready
    When the train looks for the open PR of "feat/8"
    Then the train stops with "no open PR for feat/8"
    And GitHub read the branch's PRs once

  Scenario: A branch with two open PRs stops the train, naming both
    Given PR #7 is open from the branch "feat/same"
    And PR #8 is open from the branch "feat/same"
    When the train looks for the open PR of "feat/same"
    Then the train stops with "2 open PRs for feat/same: #7, #8"

  Scenario: A fork's PR from a branch of the same name isn't the branch's PR
    Given PR #9 is open from "outsider"'s fork, from the branch "feat/7"
    When the train looks for the open PR of "feat/7"
    Then the train stops with "no open PR for feat/7"

  Scenario: A fork's PR beside the branch's own PR doesn't hide it
    Given PR #7 is open and ready
    And PR #9 is open from "outsider"'s fork, from the branch "feat/7"
    When the train looks for the open PR of "feat/7"
    Then it finds PR #7

  Scenario: A failed read of main's rules is read again, and the rules decide
    Given main's rules require only "Lint"
    And GitHub fails the first read of main's rules
    When the train reads main's required checks twice
    Then the required checks are "Lint"
    And GitHub read main's rules twice

  Scenario: A read of main's rules that keeps failing stops the train and isn't remembered
    Given main's rules require only "Lint"
    And GitHub fails every read of main's rules
    When the train reads main's required checks
    Then the train stops with "couldn't read main's rules"
    And it says nothing about "using"
    When GitHub answers again and the train reads main's required checks
    Then the required checks are "Lint"

  Scenario: Main's rules that require no check put the configured list in force
    Given main's rules require no check
    When the train reads main's required checks twice
    Then the required checks are the configured list
    And the train says "the rules API gave no required checks; using"
    And GitHub read main's rules once

  Scenario: A failed read of the jobs of main's failed run is read again, and the jobs decide
    Only the required checks gate: a run that failed in an optional job alone
    doesn't hold the train, so a failed read of its jobs is no red main.

    Given main's CI on the tested commit failed only in the optional job "Service managers (launchd)"
    And GitHub fails the first read of the run's jobs
    When PR #12 waits for main's CI
    Then the wait ends
    And the train says "couldn't read the jobs of run 50; retrying"

  Scenario: A read of the jobs of main's failed run that keeps failing stops the train, naming the read
    Given main's CI on the tested commit failed only in the optional job "Service managers (launchd)"
    And GitHub fails every read of the run's jobs
    When PR #12 waits for main's CI
    Then the train's stop reads "couldn't read the jobs of run 50 for 15 min"

  Scenario: A failed read of a job's annotations is read again, and a capacity drop waits out its backoff
    Given main's CI canceled the macOS check once for want of a runner
    And GitHub fails the first read of the jobs' annotations
    When PR #12 waits for main's CI
    Then main's run was rerun once, after at least 5 minutes

  Scenario: A read of a job's annotations that keeps failing stops the train, naming the read
    Given main's CI canceled the macOS check once for want of a runner
    And GitHub fails every read of the jobs' annotations
    When PR #12 waits for main's CI
    Then the train's stop reads "couldn't read the annotations of job 7 for 15 min"
    And main's run was never rerun

  Scenario: A failed read of a PR's CI runs is read again, and a job GitHub never started is rerun
    Given PR #7's CI never started the macOS check, with no capacity notice
    And GitHub fails the first read of the CI runs
    When a failed check on PR #7 is checked for a job GitHub never started
    Then the PR's run was rerun once
    And the train says "couldn't read the CI runs of feat/7; retrying"

  Scenario: A read of a PR's CI runs that keeps failing stops the train, naming the read
    Given PR #7's CI never started the macOS check, with no capacity notice
    And GitHub fails every read of the CI runs
    When a failed check on PR #7 is checked for a job GitHub never started
    Then the train's stop reads "couldn't read the CI runs of feat/7 for 15 min"
    And main's run was never rerun

  Scenario: A read of a PR's jobs that keeps failing stops the train, naming the read
    Given PR #7's CI never started the macOS check, with no capacity notice
    And GitHub fails every read of the run's jobs
    When a failed check on PR #7 is checked for a job GitHub never started
    Then the train's stop reads "couldn't read the jobs of run 50 for 15 min"

  Scenario: Reads of the dispatched runs that fail past the wait for a run are no "no run showed"
    Given a combined run was dispatched on "train/x"
    And GitHub fails every read of the CI runs for 6 minutes
    When the train looks for the combined run on "train/x"
    Then it finds run 100

  Scenario: Reads of the dispatched runs that keep failing stop the train, naming the read
    Given a combined run was dispatched on "train/x"
    And GitHub fails every read of the CI runs
    When the train looks for the combined run on "train/x"
    Then the train stops with "couldn't read the CI runs of train/x for 15 min"

  Scenario: Only GitHub's answer says no dispatched run showed
    Given a combined run was dispatched on "train/y"
    When the train looks for the combined run on "train/x"
    Then it finds no run

  Scenario: A dispatched run that shows only after the 5 minutes' wait for it is no run
    Given a combined run was dispatched on "train/x", showing after 305 seconds
    When the train looks for the combined run on "train/x"
    Then it finds no run

  Scenario: A failed read before asking CodeRabbit is read again, and its review of the tested head stands
    Given PR #7 is open and ready, and CodeRabbit found nothing on its head
    And GitHub fails the first read of PR #7
    When the train asks CodeRabbit to review PR #7's head
    Then CodeRabbit wasn't asked again
    And the train says "#7 CodeRabbit already found nothing on ccccccccc"

  Scenario: A read before asking CodeRabbit that keeps failing stops the train, naming the read
    Given PR #7 is open and ready, and CodeRabbit found nothing on its head
    And GitHub fails every read of PR #7
    When the train asks CodeRabbit to review PR #7's head
    Then the train stops with "couldn't read #7 for 15 min; auto-merge not turned on"
    And CodeRabbit wasn't asked again

  Scenario: A failed read of the open PRs is read again before a parked PR is taken
    Given the slot limit is 4
    And 3 counted PRs are open
    And PR #7 is open and parked
    And GitHub fails the first read of the open PRs
    When the train takes PR #7
    Then PR #7 is no longer parked
    And the train says "couldn't read the open PRs; retrying"

  Scenario: A read of the open PRs that keeps failing leaves a parked PR parked, naming the read
    Given the slot limit is 4
    And 3 counted PRs are open
    And PR #7 is open and parked
    And GitHub fails every read of the open PRs
    When the train takes PR #7
    Then the train stops with "couldn't read the open PRs for 15 min; #7 stays parked"
    And PR #7 is still parked
