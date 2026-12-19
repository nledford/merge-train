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
